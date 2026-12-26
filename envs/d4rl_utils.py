"""D4RL Adroit environment and offline-dataset construction.

Ported from the PCBF runner's ``envs/d4rl_utils.py`` so that the Adroit
results use the same episode-boundary and bootstrap-mask conventions.  The
legacy ``d4rl``/``gym`` stack is imported lazily, only for Adroit names.
"""

from __future__ import annotations

import gymnasium
import numpy as np

ADROIT_TASKS = ("pen", "door", "hammer", "relocate")


def is_adroit(env_name):
    """Return whether ``env_name`` is a D4RL Adroit dataset such as ``pen-cloned-v1``."""
    return env_name.split("-", 1)[0] in ADROIT_TASKS


def make_env(env_name):
    """Make an unwrapped D4RL Adroit environment through the Gym v21 shim."""
    import d4rl.hand_manipulation_suite  # noqa: F401  (registers the Adroit envs)
    import shimmy  # noqa: F401  (gymnasium>=1.0 only has a placeholder for the Gym v21 shim)

    return gymnasium.make("GymV21Environment-v0", env_id=env_name)


def get_dataset(env):
    """Return D4RL transitions as a dict with PCBF's ``terminals``/``masks`` fields.

    ``terminals`` marks the end of a stored trajectory (a true terminal, or a
    break between consecutive transitions); ``masks`` is zero only for true
    terminals, so time-limit truncations still bootstrap.
    """
    import d4rl

    # ``env`` is the gymnasium shim; d4rl expects the underlying gym env.
    dataset = d4rl.qlearning_dataset(env.unwrapped.gym_env)

    d4rl_terminals = dataset["terminals"].astype(np.float32)
    trajectory_breaks = (
        np.linalg.norm(dataset["observations"][1:] - dataset["next_observations"][:-1], axis=-1) > 1e-6
    )
    terminals = np.ones_like(d4rl_terminals)
    terminals[:-1] = (trajectory_breaks | (d4rl_terminals[:-1] == 1.0)).astype(np.float32)
    masks = 1.0 - d4rl_terminals

    return dict(
        observations=dataset["observations"].astype(np.float32),
        actions=dataset["actions"].astype(np.float32),
        next_observations=dataset["next_observations"].astype(np.float32),
        terminals=terminals,
        rewards=dataset["rewards"].astype(np.float32),
        masks=masks,
    )
