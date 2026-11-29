import gymnasium as gym
import numpy as np
import sdge_microgrid.env.register  # noqa: F401

from sdge_microgrid.constants import ENV_ID, EPISODE_HOURS, OBS_DIM


def test_env_spaces_and_episode(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="normal")
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert env.action_space.shape == (2,)
    total_r = 0.0
    for _ in range(EPISODE_HOURS):
        action = env.action_space.sample()
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        assert obs.shape == (OBS_DIM,)
        assert 0.1 - 1e-6 <= obs[0] <= 0.95 + 1e-6
        if trunc or term:
            break
    assert trunc is True
    assert info["t"] == EPISODE_HOURS
    assert np.isfinite(total_r)
    env.close()


def test_island_forces_zero_grid_cost(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="highrisk")
    env.reset(seed=1)
    env.unwrapped.g = 0
    # Night hour with no PV surplus: charge command must not invent grid energy.
    env.unwrapped.t = 3
    obs, r, term, trunc, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert info["c_grid"] == 0.0
    assert info["p_batt"] >= -1e-9
    env.close()


def test_island_allows_charge_from_pv_surplus(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="normal")
    env.reset(seed=0)
    env.unwrapped.g = 0
    # Force a sunny hour index if possible; otherwise poke PV via week arrays.
    t = int(np.argmax(env.unwrapped._week.pv))
    env.unwrapped.t = t
    env.unwrapped._week.pcrit[t] = 0.5
    env.unwrapped._week.pflex[t] = 0.5
    env.unwrapped._week.pv[t] = 8.0
    env.unwrapped.soc = 0.5
    _, _, _, _, info = env.step(np.array([-1.0, 1.0], dtype=np.float32))
    assert info["c_grid"] == 0.0
    assert info["p_batt"] < 0.0  # charging from surplus PV
    env.close()


def test_reset_options_override(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir))
    _, info = env.reset(seed=2, options={"start_hour": 2000, "scenario": "highrisk"})
    assert info["t"] == 0
    assert env.unwrapped._week.start_hour == 2000
    assert env.unwrapped._week.rho.mean() > 0.4
    env.close()


def test_mix_scenario_samples_both(processed_data_dir):
    env = gym.make(
        ENV_ID,
        data_dir=str(processed_data_dir),
        scenario="mix",
        highrisk_prob=0.5,
    )
    seen = set()
    for seed in range(40):
        _, info = env.reset(seed=seed)
        seen.add(info["scenario"])
        if seen == {"normal", "highrisk"}:
            break
    assert seen == {"normal", "highrisk"}
    env.close()


def test_island_survival_shield_sheds_and_covers_critical(processed_data_dir):
    env = gym.make(
        ENV_ID,
        data_dir=str(processed_data_dir),
        start_hour=0,
        scenario="normal",
        island_survival_shield=True,
    )
    env.reset(seed=0)
    env.unwrapped.g = 0
    t = 3
    env.unwrapped.t = t
    env.unwrapped._week.pcrit[t] = 2.0
    env.unwrapped._week.pflex[t] = 5.0
    env.unwrapped._week.pv[t] = 0.0
    env.unwrapped.soc = 0.8
    # Agent refuses to shed and tries to idle — shield must override.
    _, _, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info["island_survival_shield"] is True
    assert info["u_shed"] == 1.0
    assert info["p_batt"] > 0.0
    assert info["l_crit"] == 0.0
    env.close()


def test_island_survival_shield_can_be_disabled(processed_data_dir):
    env = gym.make(
        ENV_ID,
        data_dir=str(processed_data_dir),
        start_hour=0,
        scenario="normal",
        island_survival_shield=False,
    )
    env.reset(seed=0)
    env.unwrapped.g = 0
    t = 3
    env.unwrapped.t = t
    env.unwrapped._week.pcrit[t] = 2.0
    env.unwrapped._week.pflex[t] = 5.0
    env.unwrapped._week.pv[t] = 0.0
    env.unwrapped.soc = 0.8
    _, _, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info["island_survival_shield"] is False
    assert info["u_shed"] == 0.0
    env.close()
