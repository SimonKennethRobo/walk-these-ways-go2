import time
import shutil
import pickle
from collections import deque, defaultdict
import copy
import os

import numpy as np
import torch
from params_proto import PrefixProto

from .actor_critic import ActorCritic
from .rollout_storage import RolloutStorage


def class_to_dict(obj) -> dict:
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_") or key == "terrain":
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result


class DataCaches:
    def __init__(self, curriculum_bins):
        from go2_gym_learn.ppo.metrics_caches import SlotCache, DistCache

        self.slot_cache = SlotCache(curriculum_bins)
        self.dist_cache = DistCache()


caches = DataCaches(1)


class RunnerArgs(PrefixProto, cli=False):
    # runner
    algorithm_class_name = 'RMA'
    num_steps_per_env = 24  # per iteration
    max_iterations = 1500  # number of policy updates

    # logging
    save_interval = 400  # check for potential saves every this many iterations
    save_video_interval = 100
    log_freq = 10

    # load and resume
    resume = False
    load_run = -1  # -1 = last run
    checkpoint = -1  # -1 = last saved model
    resume_path = None  # path to checkpoint file (ac_weights_last.pt)
    resume_curriculum = True


class Runner:

    def __init__(self, env, device='cpu', log_dir=None):
        from .ppo import PPO
        from torch.utils.tensorboard import SummaryWriter

        self.device = device
        self.env = env

        if log_dir is None:
            from datetime import datetime, timezone
            from go2_gym import MINI_GYM_ROOT_DIR
            now = datetime.now(timezone.utc).strftime('%Y-%m-%d/%H%M%S')
            log_dir = os.path.join(MINI_GYM_ROOT_DIR, 'runs', f'run_{now}')

        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.join(log_dir, 'checkpoints'), exist_ok=True)

        self.writer = SummaryWriter(log_dir=log_dir)

        # Save env config so play.py can reconstruct it
        try:
            cfg_dict = class_to_dict(self.env.env.cfg)
            with open(os.path.join(log_dir, 'parameters.pkl'), 'wb') as f:
                pickle.dump({"Cfg": cfg_dict}, f)
        except Exception as e:
            print(f"Warning: could not save parameters.pkl: {e}")

        # Create latest-run symlink for easy access from play.py
        try:
            from go2_gym import MINI_GYM_ROOT_DIR
            latest = os.path.join(MINI_GYM_ROOT_DIR, 'runs', 'latest-run')
            if os.path.exists(latest) or os.path.islink(latest):
                os.remove(latest)
            os.symlink(log_dir, latest)
        except Exception as e:
            print(f"Warning: could not create latest-run symlink: {e}")

        actor_critic = ActorCritic(self.env.num_obs,
                                   self.env.num_privileged_obs,
                                   self.env.num_obs_history,
                                   self.env.num_actions,
                                   ).to(self.device)

        if RunnerArgs.resume:
            weights = torch.load(RunnerArgs.resume_path, map_location='cpu')
            actor_critic.load_state_dict(state_dict=weights)

            if hasattr(self.env, "curricula") and RunnerArgs.resume_curriculum:
                curriculum_path = os.path.join(
                    os.path.dirname(RunnerArgs.resume_path), '..', 'curriculum', 'distribution.pkl')
                distributions = []
                with open(curriculum_path, 'rb') as f:
                    while True:
                        try:
                            distributions.append(pickle.load(f))
                        except EOFError:
                            break
                distribution_last = distributions[-1]["distribution"]
                gait_names = [key[8:] if key.startswith("weights_") else None
                              for key in distribution_last.keys()]
                for gait_id, gait_name in enumerate(self.env.category_names):
                    self.env.curricula[gait_id].weights = distribution_last[f"weights_{gait_name}"]
                    print(gait_name)

        self.alg = PPO(actor_critic, device=self.device)
        self.num_steps_per_env = RunnerArgs.num_steps_per_env

        # init storage and model
        self.alg.init_storage(self.env.num_train_envs, self.num_steps_per_env, [self.env.num_obs],
                              [self.env.num_privileged_obs], [self.env.num_obs_history], [self.env.num_actions])

        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.last_recording_it = 0

        self.env.reset()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False, eval_freq=100, curriculum_dump_freq=500, eval_expert=False):
        start_time = time.time()
        epoch_time = time.time()

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf,
                                                             high=int(self.env.max_episode_length))

        num_train_envs = self.env.num_train_envs

        obs_dict = self.env.get_observations()
        obs, privileged_obs, obs_history = obs_dict["obs"], obs_dict["privileged_obs"], obs_dict["obs_history"]
        obs, privileged_obs, obs_history = obs.to(self.device), privileged_obs.to(self.device), obs_history.to(
            self.device)
        self.alg.actor_critic.train()

        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        rewbuffer_eval = deque(maxlen=100)
        lenbuffer_eval = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        train_metrics = defaultdict(list)
        eval_metrics = defaultdict(list)

        curriculum_dir = os.path.join(self.log_dir, 'curriculum')

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions_train = self.alg.act(obs[:num_train_envs], privileged_obs[:num_train_envs],
                                                 obs_history[:num_train_envs])
                    if eval_expert:
                        actions_eval = self.alg.actor_critic.act_teacher(obs_history[num_train_envs:],
                                                                         privileged_obs[num_train_envs:])
                    else:
                        actions_eval = self.alg.actor_critic.act_student(obs_history[num_train_envs:])
                    ret = self.env.step(torch.cat((actions_train, actions_eval), dim=0))
                    obs_dict, rewards, dones, infos = ret
                    obs, privileged_obs, obs_history = obs_dict["obs"], obs_dict["privileged_obs"], obs_dict[
                        "obs_history"]

                    obs, privileged_obs, obs_history, rewards, dones = obs.to(self.device), privileged_obs.to(
                        self.device), obs_history.to(self.device), rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(rewards[:num_train_envs], dones[:num_train_envs], infos)

                    if 'train/episode' in infos:
                        for k, v in infos['train/episode'].items():
                            try:
                                train_metrics[k].append(float(v) if not hasattr(v, 'item') else v.item())
                            except Exception:
                                pass

                    if 'eval/episode' in infos:
                        for k, v in infos['eval/episode'].items():
                            try:
                                eval_metrics[k].append(float(v) if not hasattr(v, 'item') else v.item())
                            except Exception:
                                pass

                    if 'curriculum' in infos:

                        cur_reward_sum += rewards
                        cur_episode_length += 1

                        new_ids = (dones > 0).nonzero(as_tuple=False)

                        new_ids_train = new_ids[new_ids < num_train_envs]
                        rewbuffer.extend(cur_reward_sum[new_ids_train].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids_train].cpu().numpy().tolist())
                        cur_reward_sum[new_ids_train] = 0
                        cur_episode_length[new_ids_train] = 0

                        new_ids_eval = new_ids[new_ids >= num_train_envs]
                        rewbuffer_eval.extend(cur_reward_sum[new_ids_eval].cpu().numpy().tolist())
                        lenbuffer_eval.extend(cur_episode_length[new_ids_eval].cpu().numpy().tolist())
                        cur_reward_sum[new_ids_eval] = 0
                        cur_episode_length[new_ids_eval] = 0

                    if 'curriculum/distribution' in infos:
                        distribution = infos['curriculum/distribution']

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(obs_history[:num_train_envs], privileged_obs[:num_train_envs])

                if it % curriculum_dump_freq == 0:
                    os.makedirs(curriculum_dir, exist_ok=True)
                    entry = {"iteration": it,
                             **caches.slot_cache.get_summary(),
                             **caches.dist_cache.get_summary()}
                    with open(os.path.join(curriculum_dir, 'info.pkl'), 'ab') as f:
                        pickle.dump(entry, f)

                    if 'curriculum/distribution' in infos:
                        dist_entry = {"iteration": it, "distribution": distribution}
                        with open(os.path.join(curriculum_dir, 'distribution.pkl'), 'ab') as f:
                            pickle.dump(dist_entry, f)

            (mean_value_loss, mean_surrogate_loss, mean_adaptation_module_loss,
             mean_decoder_loss, mean_decoder_loss_student, mean_adaptation_module_test_loss,
             mean_decoder_test_loss, mean_decoder_test_loss_student) = self.alg.update()
            stop = time.time()
            learn_time = stop - start

            if RunnerArgs.save_video_interval:
                self.log_video(it)

            self.tot_timesteps += self.num_steps_per_env * self.env.num_envs

            if it % RunnerArgs.log_freq == 0:
                now = time.time()
                self.writer.add_scalar('time/elapsed_s', now - start_time, it)
                self.writer.add_scalar('time/iter_s', now - epoch_time, it)
                epoch_time = now

                self.writer.add_scalar('train/adaptation_loss', mean_adaptation_module_loss, it)
                self.writer.add_scalar('train/value_loss', mean_value_loss, it)
                self.writer.add_scalar('train/surrogate_loss', mean_surrogate_loss, it)
                self.writer.add_scalar('train/decoder_loss', mean_decoder_loss, it)
                self.writer.add_scalar('train/decoder_loss_student', mean_decoder_loss_student, it)
                self.writer.add_scalar('train/decoder_test_loss', mean_decoder_test_loss, it)
                self.writer.add_scalar('train/decoder_test_loss_student', mean_decoder_test_loss_student, it)
                self.writer.add_scalar('train/adaptation_module_test_loss', mean_adaptation_module_test_loss, it)
                self.writer.add_scalar('train/timesteps', self.tot_timesteps, it)

                for k, vals in train_metrics.items():
                    if vals:
                        self.writer.add_scalar(f'train/episode/{k}', np.mean(vals), it)
                train_metrics.clear()

                for k, vals in eval_metrics.items():
                    if vals:
                        self.writer.add_scalar(f'eval/episode/{k}', np.mean(vals), it)
                eval_metrics.clear()

                if rewbuffer:
                    self.writer.add_scalar('train/mean_reward', np.mean(rewbuffer), it)
                    self.writer.add_scalar('train/mean_episode_length', np.mean(lenbuffer), it)
                if rewbuffer_eval:
                    self.writer.add_scalar('eval/mean_reward', np.mean(rewbuffer_eval), it)
                    self.writer.add_scalar('eval/mean_episode_length', np.mean(lenbuffer_eval), it)

                self.writer.flush()

            if it % RunnerArgs.save_interval == 0:
                self._save_checkpoint(it)

            self.current_learning_iteration += num_learning_iterations

        self._save_checkpoint(it)
        self.writer.close()

    def _save_checkpoint(self, it):
        ckpt_dir = os.path.join(self.log_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)

        weights_path = os.path.join(ckpt_dir, f'ac_weights_{it:06d}.pt')
        torch.save(self.alg.actor_critic.state_dict(), weights_path)
        shutil.copy(weights_path, os.path.join(ckpt_dir, 'ac_weights_last.pt'))

        adaptation_module_path = os.path.join(ckpt_dir, 'adaptation_module_latest.jit')
        adaptation_module = copy.deepcopy(self.alg.actor_critic.adaptation_module).to('cpu')
        traced_script_adaptation_module = torch.jit.script(adaptation_module)
        traced_script_adaptation_module.save(adaptation_module_path)

        body_path = os.path.join(ckpt_dir, 'body_latest.jit')
        body_model = copy.deepcopy(self.alg.actor_critic.actor_body).to('cpu')
        traced_script_body_module = torch.jit.script(body_model)
        traced_script_body_module.save(body_path)

    def log_video(self, it):
        if it - self.last_recording_it >= RunnerArgs.save_video_interval:
            self.env.start_recording()
            if self.env.num_eval_envs > 0:
                self.env.start_recording_eval()
            print("START RECORDING")
            self.last_recording_it = it

        frames = self.env.get_complete_frames()
        if len(frames) > 0:
            self.env.pause_recording()
            print("LOGGING VIDEO")
            self._save_video(frames, f'videos/{it:05d}.mp4')

        if self.env.num_eval_envs > 0:
            frames = self.env.get_complete_frames_eval()
            if len(frames) > 0:
                self.env.pause_recording_eval()
                print("LOGGING EVAL VIDEO")
                self._save_video(frames, f'videos/{it:05d}_eval.mp4')

    def _save_video(self, frames, relative_path):
        video_path = os.path.join(self.log_dir, relative_path)
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        try:
            import imageio
            imageio.mimwrite(video_path, frames, fps=int(1 / self.env.dt))
        except ImportError:
            print("imageio not installed; skipping video save. Run: pip install imageio[ffmpeg]")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    def get_expert_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_expert
