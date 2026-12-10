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


def _series_last(value: Any) -> float:
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return 0.0
        return float(value[-1])
    return float(value)


def extract_sdge_step_info(citylearn_env: Any) -> dict[str, float]:
    """SDG&E-proxy fields from CityLearn buildings after a step.

    - ``g``: 1.0 grid-up, 0.0 if any building reports ``power_outage``
    - ``p_crit`` / ``l_crit``: non-shiftable demand / unmet during outage buildings
    - ``c_grid``: sum of ``net_electricity_consumption_cost`` (SDG&E TOU baked in)
    """
    p_crit = 0.0
    l_crit = 0.0
    c_grid = 0.0
    any_outage = False
    for building in citylearn_env.buildings:
        ns = _series_last(building.non_shiftable_load)
        ets = _series_last(building.energy_to_non_shiftable_load)
        c_grid += _series_last(building.net_electricity_consumption_cost)
        if bool(building.power_outage):
            any_outage = True
            p_crit += ns
            l_crit += max(0.0, ns - ets)
    return {
        "g": 0.0 if any_outage else 1.0,
        "p_crit": p_crit,
        "l_crit": l_crit,
        "c_grid": c_grid,
    }


class CityLearnGymnasiumEnv(Env):
    """Flatten central-agent CityLearn (gym) into a single Gymnasium Box env."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        citylearn_env: Any,
        *,
        shaped_reward: bool = False,
        reward_mode: str = "outage_gated",
        w_bill: float = 0.1,
        w_surv: float = 10.0,
    ) -> None:
        super().__init__()
        self.env = citylearn_env
        self.shaped_reward = bool(shaped_reward)
        if reward_mode not in ("additive", "outage_gated"):
            raise ValueError(
                f"reward_mode must be 'additive' or 'outage_gated'; got {reward_mode!r}"
            )
        self.reward_mode = reward_mode
        self.w_bill = float(w_bill)
        self.w_surv = float(w_surv)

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

        metrics = extract_sdge_step_info(self.env)
        info = dict(info or {})
        info.update(metrics)
        info["reward_citylearn"] = reward

        if self.shaped_reward:
            if self.reward_mode == "outage_gated":
                # Island: survival only. Grid-up: bill only. CityLearn reward
                # excluded from training (kept in info for debugging).
                if metrics["g"] < 0.5:
                    reward = -self.w_surv * metrics["l_crit"]
                else:
                    reward = -self.w_bill * metrics["c_grid"]
            else:  # additive (legacy)
                reward = (
                    reward
                    + self.w_bill * (-metrics["c_grid"])
                    + self.w_surv * (-metrics["l_crit"])
                )
            info["reward_mode"] = self.reward_mode
        info["reward"] = float(reward)

        return _as_float32_vec(obs), reward, bool(terminated), bool(truncated), info

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
