#!/usr/bin/env python3
"""Train SB3 PPO on official CityLearn Challenge 2023 (+ SDG&E TOU) env.

Requires the Challenge-2023 venv (Python 3.10 + CityLearn==2.1b12 + SB3):
  bash scripts/run_citylearn2023.sh scripts/train_ppo_citylearn2023.py --seed 0 --timesteps 10000

TIDE:
  bash tide/launch_ppo_citylearn2023_seed.sh 0
  bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--schema",
        default="data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json",
        help="Challenge-2023 schema (bundled or prepared under data/raw/…)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--results-dir", default="results_ppo_citylearn2023")
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    args = ap.parse_args()

    schema = Path(args.schema)
    if not schema.exists():
        raise SystemExit(
            f"Missing {schema}. Run:\n"
            "  bash scripts/run_citylearn2023.sh scripts/prepare_citylearn_2023_sdge.py --smoke"
        )

    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from sdge_microgrid.citylearn_bridge import make_citylearn_env
    from sdge_microgrid.citylearn_gymnasium import CityLearnGymnasiumEnv

    results = Path(args.results_dir)
    seed_dir = results / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "run_config.json").write_text(
        json.dumps(
            {
                "schema": str(schema),
                "seed": args.seed,
                "timesteps": args.timesteps,
                "device": args.device,
                "algo": "ppo",
                "citylearn": "2.1b12",
                "challenge": "2023",
            },
            indent=2,
        )
        + "\n"
    )

    def _make():
        raw = make_citylearn_env(schema, central_agent=True)
        # Ensure outage model sees integer day counts (2.1b12 quirk).
        return Monitor(CityLearnGymnasiumEnv(raw))

    env = DummyVecEnv([_make])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        verbose=1,
        seed=args.seed,
        device=args.device,
    )
    print(
        f"PPO CityLearn2023 seed={args.seed} timesteps={args.timesteps} "
        f"device={args.device} schema={schema}"
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    out_path = seed_dir / "ppo_citylearn2023.zip"
    model.save(str(out_path))
    print(f"Saved {out_path}")

    # Short deterministic rollout for a sanity metric
    eval_env = _make()
    obs, _ = eval_env.reset(seed=args.seed + 10_000)
    rewards = []
    for _ in range(168):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, _info = eval_env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            obs, _ = eval_env.reset()
    mean_r = float(np.mean(rewards)) if rewards else 0.0
    (seed_dir / "eval_smoke.json").write_text(
        json.dumps({"mean_reward_168": mean_r, "n_steps": len(rewards)}, indent=2) + "\n"
    )
    print(f"Eval smoke mean_reward_168={mean_r:.4f}")
    eval_env.close()
    env.close()


if __name__ == "__main__":
    main()
