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
        island_shield: bool = False,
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
        self.island_shield = bool(island_shield)
        self.shield_reserve_soc = 0.95
        # Per-building action layout for the shield (central-agent flat vector).
        self._action_layout: list[tuple[int, dict[str, int]]] = []
        offset = 0
        for building in citylearn_env.buildings:
            names = list(building.active_actions)
            self._action_layout.append(
                (offset, {name: i for i, name in enumerate(names)})
            )
            offset += len(names)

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

    def _upcoming_outage(self, building: Any) -> bool:
        """Outage state of the timestep the pending action applies to."""
        sig = getattr(building, "_Building__power_outage_signal", None)
        if sig is None:
            sig = getattr(building, "power_outage_signal", None)
        if sig is not None:
            t = int(self.env.time_step) + 1
            if 0 <= t < len(sig):
                return bool(sig[t])
        return bool(building.power_outage)

    def _apply_island_shield(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        """Critical-first island rule (Lane C), empirically validated:

        - Outage: shed cooling, idle DHW storage, max-discharge battery
          (serves non-shiftable critical load).
        - Grid-up: force battery charge while below reserve SoC so a full
          battery is available when PSPS hits (discharge-only shields were
          flat at 41.5%; charge+discharge reaches 49.5%).
        """
        applied = False
        low = self.action_space.low
        high = self.action_space.high
        for building, (offset, idx) in zip(self.env.buildings, self._action_layout):
            i_batt = offset + idx["electrical_storage"] if "electrical_storage" in idx else None
            if self._upcoming_outage(building):
                applied = True
                if "cooling_device" in idx:
                    action[offset + idx["cooling_device"]] = 0.0
                if "dhw_storage" in idx:
                    action[offset + idx["dhw_storage"]] = 0.0
                if i_batt is not None:
                    action[i_batt] = low[i_batt]  # max discharge for critical load
            elif i_batt is not None:
                soc = _series_last(getattr(building.electrical_storage, "soc", 1.0))
                if soc < self.shield_reserve_soc:
                    action[i_batt] = high[i_batt]  # charge toward reserve
                else:
                    action[i_batt] = max(0.0, float(action[i_batt]))  # hold reserve
        return action, applied

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        shield_applied = False
        if self.island_shield:
            action, shield_applied = self._apply_island_shield(action.copy())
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
        info["island_shield"] = shield_applied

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
