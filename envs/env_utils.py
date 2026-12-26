"""Environment and offline-dataset construction (OGBench and D4RL Adroit)."""

from __future__ import annotations

import collections
import re
import time

import gymnasium
import numpy as np
import ogbench as ogbench_pkg
from gymnasium.spaces import Box

from utils.datasets import Dataset


class EpisodeMonitor(gymnasium.Wrapper):
    """Attach episode statistics to the final transition's ``info`` dict."""

    def __init__(self, env, filter_regexes=None):
        super().__init__(env)
        self.total_timesteps = 0
        self.filter_regexes = list(filter_regexes or ())
        self._reset_stats()

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        # Copy before filtering because some environments reuse their info dict.
        info = dict(info)
        for filter_regex in self.filter_regexes:
            for key in list(info):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += float(reward)
        self.episode_length += 1
        self.total_timesteps += 1
        info["total"] = {"timesteps": self.total_timesteps}

        if terminated or truncated:
            episode = {
                "final_reward": reward,
                "return": self.reward_sum,
                "length": self.episode_length,
                "duration": time.time() - self.start_time,
            }
            if hasattr(self.unwrapped, "get_normalized_score"):
                episode["normalized_return"] = (
                    self.unwrapped.get_normalized_score(episode["return"]) * 100.0
                )
            info["episode"] = episode
        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


class FrameStackWrapper(gymnasium.Wrapper):
    """Stack observations along the channel/feature axis."""

    def __init__(self, env, num_stack):
        if int(num_stack) != num_stack or num_stack < 1:
            raise ValueError(f"num_stack must be a positive integer, got {num_stack!r}")
        if not isinstance(env.observation_space, Box):
            raise TypeError("FrameStackWrapper currently requires a Box observation space")
        super().__init__(env)
        self.num_stack = int(num_stack)
        self.frames = collections.deque(maxlen=self.num_stack)

        low = np.concatenate([self.observation_space.low] * self.num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * self.num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        if len(self.frames) != self.num_stack:
            raise RuntimeError("Frame stack is not initialized; call reset() first")
        return np.concatenate(tuple(self.frames), axis=-1)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.num_stack):
            self.frames.append(observation)
        info = dict(info)
        if "goal" in info:
            info["goal"] = np.concatenate([info["goal"]] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(observation)
        return self.get_observation(), reward, terminated, truncated, info


def _to_dataset(data, split_name):
    if data is None:
        return None
    dataset = data if isinstance(data, Dataset) else Dataset.create(**data)
    required = {"observations", "actions", "next_observations", "rewards", "masks", "terminals"}
    missing = required.difference(dataset.keys())
    if missing:
        raise KeyError(f"OGBench {split_name} dataset is missing fields: {sorted(missing)}")
    return dataset


def _clip_dataset_actions(dataset, action_clip_eps):
    if dataset is None or action_clip_eps is None:
        return dataset
    if not 0.0 <= action_clip_eps < 1.0:
        raise ValueError("action_clip_eps must lie in [0, 1)")
    clipped_actions = np.clip(
        dataset["actions"],
        -1.0 + action_clip_eps,
        1.0 - action_clip_eps,
    )
    # Re-wrap explicitly instead of depending on FrozenDict.copy preserving a
    # subclass and its sampling attributes across Flax versions.
    fields = dict(dataset)
    fields["actions"] = clipped_actions
    return Dataset.create(**fields)


def make_env_and_datasets(env_name, frame_stack=None, action_clip_eps=1e-5):
    """Create an environment, evaluation copy, and train/val data.

    OGBench names go through the OGBench API.  D4RL Adroit names
    (``pen``/``door``/``hammer``/``relocate``) use the PCBF D4RL path, which
    imports the legacy ``d4rl`` stack only when such a name is requested and
    has no validation split.  Any other name fails at the OGBench API boundary.
    """
    from envs import d4rl_utils

    if d4rl_utils.is_adroit(env_name):
        env = EpisodeMonitor(d4rl_utils.make_env(env_name))
        eval_env = EpisodeMonitor(d4rl_utils.make_env(env_name))
        train_dataset = _to_dataset(d4rl_utils.get_dataset(env), "training")
        val_dataset = None
    else:
        if not hasattr(ogbench_pkg, "make_env_and_datasets"):
            raise ImportError(
                "The third-party 'ogbench' package is shadowed by a local module or "
                "directory named 'ogbench'. Rename it or remove it from sys.path."
            )

        env, train_data, val_data = ogbench_pkg.make_env_and_datasets(env_name)
        eval_env = ogbench_pkg.make_env_and_datasets(env_name, env_only=True)

        filter_regexes = [r".*privileged.*", r".*proprio.*"]
        env = EpisodeMonitor(env, filter_regexes=filter_regexes)
        eval_env = EpisodeMonitor(eval_env, filter_regexes=filter_regexes)
        train_dataset = _to_dataset(train_data, "training")
        val_dataset = _to_dataset(val_data, "validation")

    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
        eval_env = FrameStackWrapper(eval_env, frame_stack)

    # Initialize wrappers once, matching the PCBF runner's behavior.
    env.reset()
    eval_env.reset()

    train_dataset = _clip_dataset_actions(train_dataset, action_clip_eps)
    val_dataset = _clip_dataset_actions(val_dataset, action_clip_eps)
    return env, eval_env, train_dataset, val_dataset
