"""Gymnasium wrapper around CityLearn==2.1b12 ``CityLearnEnv`` for SB3 PPO."""

from __future__ import annotations

from typing import Any, SupportsFloat

import numpy as np
from gymnasium import Env, spaces


def _as_float32_vec(x: Any) -> np.ndarray:
    if isinstance(x, (list, tuple)):
        if len(x) == 1 and isinstance(x[0], (list, tuple, np.ndarray)):
            x = x[0]
        x = np.asarray(x, dtype=np.float32)
    else:
        x = np.asarray(x, dtype=np.float32)
    return x.reshape(-1)


class CityLearnGymnasiumEnv(Env):
    """Flatten central-agent CityLearn (gym) into a single Gymnasium Box env."""

    metadata = {"render_modes": []}

    def __init__(self, citylearn_env: Any) -> None:
        super().__init__()
        self.env = citylearn_env

        obs_space = citylearn_env.observation_space
        act_space = citylearn_env.action_space
        if isinstance(obs_space, list):
            if len(obs_space) != 1:
                raise ValueError(
                    "Expected central_agent=True (one observation space); "
                    f"got {len(obs_space)}. Re-prepare schema with central_agent."
                )
            obs_space = obs_space[0]
        if isinstance(act_space, list):
            if len(act_space) != 1:
                raise ValueError(
                    "Expected central_agent=True (one action space); "
                    f"got {len(act_space)}."
                )
            act_space = act_space[0]

        self.observation_space = spaces.Box(
            low=np.asarray(obs_space.low, dtype=np.float32).reshape(-1),
            high=np.asarray(obs_space.high, dtype=np.float32).reshape(-1),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.asarray(act_space.low, dtype=np.float32).reshape(-1),
            high=np.asarray(act_space.high, dtype=np.float32).reshape(-1),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        # 2.1b12 ignores seed on reset; set numpy seed if provided.
        if seed is not None:
            np.random.seed(seed)
        out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return _as_float32_vec(obs), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        # CityLearn central_agent expects a list with one action vector.
        out = self.env.step([action])
        if len(out) == 5:
            obs, reward, terminated, truncated, info = out
        else:
            obs, reward, done, info = out
            terminated, truncated = bool(done), False

        if isinstance(reward, (list, tuple, np.ndarray)):
            reward = float(np.mean(np.asarray(reward, dtype=np.float64)))
        else:
            reward = float(reward)

        info = dict(info or {})
        return _as_float32_vec(obs), reward, bool(terminated), bool(truncated), info

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
