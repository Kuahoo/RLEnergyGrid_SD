#!/usr/bin/env python3
"""Train SB3 PPO on official CityLearn Challenge 2023 (+ SDG&E TOU) env.

Requires the Challenge-2023 venv (Python 3.10 + CityLearn==2.1b12 + SB3):
  bash scripts/run_citylearn2023.sh scripts/train_ppo_citylearn2023.py --seed 0 --timesteps 10000

Fine-tune (shaped reward + resume):
  bash scripts/run_citylearn2023.sh scripts/train_ppo_citylearn2023.py \\
    --seed 0 --resume results_ppo_citylearn2023/seed_0/ppo_citylearn2023.zip \\
    --shaped-reward --results-dir results_ppo_citylearn2023_ft --timesteps 100000

TIDE:
  bash tide/launch_ppo_citylearn2023_seed.sh 0
  bash tide/launch_ppo_citylearn2023_finetune_parallel.sh 0,1,2,3,4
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
    ap.add_argument(
        "--resume",
        default="",
        help="Path to existing PPO zip to continue from (fine-tune).",
    )
    ap.add_argument(
        "--shaped-reward",
        action="store_true",
        help="Use SDG&E-proxy reward (see --reward-mode) instead of raw CityLearn.",
    )
    ap.add_argument(
        "--reward-mode",
        default="outage_gated",
        choices=("additive", "outage_gated"),
        help="outage_gated: island=-w_surv*l_crit, grid=-w_bill*c_grid (no CityLearn "
        "term). additive (legacy): r_cl + w_bill*(-c_grid) + w_surv*(-l_crit).",
    )
    ap.add_argument("--w-bill", type=float, default=0.1)
    ap.add_argument("--w-surv", type=float, default=10.0)
    ap.add_argument(
        "--island-shield",
        action="store_true",
        help="Lane C action shield: grid-up keep battery at reserve; outage shed "
        "cooling/DHW and max-discharge battery for critical load.",
    )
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
    from sdge_microgrid.citylearn_metrics import summarize_infos

    results = Path(args.results_dir)
    seed_dir = results / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    resume_path = Path(args.resume) if args.resume else None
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
                "resume": str(resume_path) if resume_path else "",
                "shaped_reward": bool(args.shaped_reward),
                "reward_mode": args.reward_mode,
                "w_bill": args.w_bill,
                "w_surv": args.w_surv,
                "island_shield": bool(args.island_shield),
            },
            indent=2,
        )
        + "\n"
    )

    def _make():
        raw = make_citylearn_env(schema, central_agent=True)
        return Monitor(
            CityLearnGymnasiumEnv(
                raw,
                shaped_reward=args.shaped_reward,
                reward_mode=args.reward_mode,
                w_bill=args.w_bill,
                w_surv=args.w_surv,
                island_shield=args.island_shield,
            )
        )

    env = DummyVecEnv([_make])
    if resume_path is not None:
        if not resume_path.exists():
            raise SystemExit(f"--resume set but missing {resume_path}")
        model = PPO.load(
            str(resume_path),
            env=env,
            device=args.device,
            custom_objects={
                "learning_rate": args.learning_rate,
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
                "n_epochs": args.n_epochs,
                "gamma": args.gamma,
                "ent_coef": args.ent_coef,
            },
        )
        # Keep optimizer LR in sync with overlay.
        model.learning_rate = args.learning_rate
        print(f"Resumed PPO from {resume_path}")
        reset_num_timesteps = False
    else:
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
        reset_num_timesteps = True

    print(
        f"PPO CityLearn2023 seed={args.seed} timesteps={args.timesteps} "
        f"device={args.device} shaped={args.shaped_reward} "
        f"reward_mode={args.reward_mode if args.shaped_reward else 'citylearn'} "
        f"schema={schema}"
    )
    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=False,
        reset_num_timesteps=reset_num_timesteps,
    )
    out_path = seed_dir / "ppo_citylearn2023.zip"
    model.save(str(out_path))
    print(f"Saved {out_path}")

    # Deterministic rollout with SDG&E-proxy metrics (no shaping for reporting;
    # shield stays on if trained with it — it is part of the deployed controller).
    raw = make_citylearn_env(schema, central_agent=True)
    eval_env = CityLearnGymnasiumEnv(
        raw, shaped_reward=False, island_shield=args.island_shield
    )
    obs, _ = eval_env.reset(seed=args.seed + 10_000)
    infos = []
    for _ in range(720):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = eval_env.step(action)
        row = dict(info)
        row["reward"] = float(reward)
        infos.append(row)
        if term or trunc:
            break
    summary = summarize_infos(infos)
    (seed_dir / "eval_smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Eval smoke survival={summary['critical_survival_rate']:.2f}% "
        f"bill=${summary['weekly_net_economic_cost']:.2f} "
        f"mean_r={summary['mean_reward']:.4f}"
    )

    # Audit log for fine-tunes (and shaped from-scratch runs).
    if resume_path is not None or args.shaped_reward:
        from sdge_microgrid.citylearn_finetune_audit import append_audit

        method = "resume_shaped" if (resume_path and args.shaped_reward) else (
            "resume" if resume_path else "shaped_from_scratch"
        )
        append_audit(
            run_id=f"ft-s{args.seed}-{args.timesteps}",
            method=method,
            results_dir=results,
            seeds=str(args.seed),
            steps=args.timesteps,
            survival=float(summary["critical_survival_rate"]),
            bill=float(summary["weekly_net_economic_cost"]),
            island_hours=float(summary["island_hours"]),
            notes=(
                f"reward_mode={args.reward_mode} shield={args.island_shield} "
                f"w_bill={args.w_bill} w_surv={args.w_surv} lr={args.learning_rate} "
                f"device={args.device} resume={resume_path or ''}"
            ),
            extra={
                "shaped_reward": bool(args.shaped_reward),
                "reward_mode": args.reward_mode,
                "island_shield": bool(args.island_shield),
                "w_bill": args.w_bill,
                "w_surv": args.w_surv,
                "learning_rate": args.learning_rate,
                "device": args.device,
                "resume": str(resume_path) if resume_path else "",
                "checkpoint": str(out_path),
                "mean_reward": float(summary["mean_reward"]),
            },
        )
        print("Appended docs/ppo_citylearn_finetune_log.md + audit.jsonl")

    eval_env.close()
    env.close()


if __name__ == "__main__":
    main()
