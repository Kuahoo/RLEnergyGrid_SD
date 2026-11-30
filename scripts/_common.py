"""Shared helpers for the command-line scripts (training, eval, plots)."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID, W_CRIT, W_FLEX
from sdge_microgrid.device import require_cuda_for_tide, resolve_device

ALGOS = {"ppo": PPO, "sac": SAC}
EVAL_FREQ = 10_000
N_EVAL_EPISODES = 20


def _merge_dict(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def load_config(
    path: Path | str = "configs/default.yaml",
    overlay: Path | str | None = None,
) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if overlay is not None:
        over = yaml.safe_load(Path(overlay).read_text()) or {}
        cfg = _merge_dict(cfg, over)
    return cfg


def load_configs(base: Path | str, overlays: list[Path | str] | None = None) -> dict:
    cfg = load_config(base, None)
    for overlay in overlays or []:
        cfg = _merge_dict(cfg, yaml.safe_load(Path(overlay).read_text()) or {})
    return cfg


def env_kwargs_from_cfg(cfg: dict) -> dict:
    """Map YAML reward / curriculum knobs onto SDGEMicrogridEnv constructor args."""
    return {
        "scenario": str(cfg.get("scenario", "mix")),
        "highrisk_prob": float(cfg.get("highrisk_prob", 0.5)),
        "w_flex": float(cfg.get("w_flex", W_FLEX)),
        "w_crit": float(cfg.get("w_crit", W_CRIT)),
        "w_flex_island": float(cfg.get("w_flex_island", 0.25)),
        "w_reserve": float(cfg.get("w_reserve", 0.0)),
        "soc_reserve": float(cfg.get("soc_reserve", 0.55)),
        "rho_reserve_threshold": float(cfg.get("rho_reserve_threshold", 0.25)),
        "island_survival_shield": bool(cfg.get("island_survival_shield", True)),
    }


def make_vec_env(
    data_dir: str | Path,
    seed: int,
    *,
    env_kwargs: dict | None = None,
) -> DummyVecEnv:
    kwargs = dict(env_kwargs or {})

    def _thunk():
        env = Monitor(gym.make(ENV_ID, data_dir=str(data_dir), **kwargs))
        env.reset(seed=seed)
        return env

    return DummyVecEnv([_thunk])


def model_path(results_dir: Path | str, algo: str, seed: int) -> Path:
    """Prefer the EvalCallback best model, fall back to the final checkpoint."""
    seed_dir = Path(results_dir) / algo / f"seed_{seed}"
    best = seed_dir / "best_model.zip"
    return best if best.exists() else seed_dir / "final_model.zip"


def _algo_kwargs(cfg: dict, algo: str) -> dict:
    """SB3 constructor kwargs from config; drop unknown non-algo keys if any."""
    return dict(cfg.get(algo, {}))


def resume_custom_objects(cfg: dict, algo: str) -> dict:
    """SB3 load() overrides so resume actually applies overlay hyperparams.

    Assigning ``model.learning_rate = ...`` after ``PPO.load`` does not update
    the internal ``lr_schedule`` / ``clip_range`` callables used in training.
    """
    algo_cfg = cfg.get(algo, {}) or {}
    custom: dict = {}
    if "learning_rate" in algo_cfg:
        lr = float(algo_cfg["learning_rate"])
        custom["learning_rate"] = lr
        custom["lr_schedule"] = get_schedule_fn(lr)
    if algo == "ppo" and "clip_range" in algo_cfg:
        custom["clip_range"] = get_schedule_fn(float(algo_cfg["clip_range"]))
    return custom


def train_main(algo: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-base", default="configs/default.yaml")
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="optional overlay YAML (repeatable), e.g. --config configs/tide_l40.yaml --config configs/finetune.yaml",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--device", default=None, help="cuda|cpu (default from config/env)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from best/final checkpoint under resume_results_dir",
    )
    parser.add_argument(
        "--resume-dir",
        default=None,
        help="directory containing {algo}/seed_{k}/best_model.zip (default: cfg resume_results_dir or results)",
    )
    args = parser.parse_args()

    cfg = load_configs(args.config_base, args.config)
    requested = args.device or cfg.get("device", "cuda")
    device = require_cuda_for_tide() if requested == "cuda" else resolve_device(requested)
    timesteps = args.timesteps or int(cfg["train_timesteps"])
    data_dir = args.data_dir or cfg["data_dir"]
    out = Path(cfg["results_dir"]) / algo / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    env_kwargs = env_kwargs_from_cfg(cfg)
    train_env = make_vec_env(data_dir, args.seed, env_kwargs=env_kwargs)
    eval_env = make_vec_env(data_dir, args.seed + 10_000, env_kwargs=env_kwargs)

    resume = bool(args.resume or cfg.get("resume", False))
    resume_root = Path(
        args.resume_dir
        or cfg.get("resume_results_dir")
        or "results"
    )
    ckpt = model_path(resume_root, algo, args.seed)

    if resume and ckpt.exists():
        print(f"Resuming {algo.upper()} seed={args.seed} from {ckpt}")
        custom_objects = resume_custom_objects(cfg, algo)
        model = ALGOS[algo].load(
            str(ckpt),
            env=train_env,
            device=device,
            custom_objects=custom_objects or None,
        )
        algo_cfg = cfg.get(algo, {}) or {}
        if algo == "ppo" and "ent_coef" in algo_cfg:
            model.ent_coef = float(algo_cfg["ent_coef"])
    else:
        if resume and not ckpt.exists():
            print(f"WARNING: --resume set but missing {ckpt}; training from scratch")
        model = ALGOS[algo](
            "MlpPolicy",
            train_env,
            device=device,
            gamma=float(cfg["gamma"]),
            seed=args.seed,
            verbose=1,
            **_algo_kwargs(cfg, algo),
        )

    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(out),
        log_path=str(out),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )
    model.learn(total_timesteps=timesteps, callback=callback, reset_num_timesteps=not resume)
    model.save(str(out / "final_model"))
    np.savez(
        out / "train_meta.npz",
        seed=args.seed,
        timesteps=timesteps,
        device=device,
        resume=resume,
        resume_from=str(ckpt) if resume and ckpt.exists() else "",
        scenario=env_kwargs.get("scenario", "normal"),
        w_crit=env_kwargs.get("w_crit", W_CRIT),
        w_reserve=env_kwargs.get("w_reserve", 0.0),
    )
    print(f"Saved {algo.upper()} seed={args.seed} device={device} resume={resume} to {out}")
