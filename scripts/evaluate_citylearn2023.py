#!/usr/bin/env python3
"""Evaluate CityLearn 2023 PPO checkpoints on SDG&E-proxy survival + TOU bill.

  bash scripts/run_citylearn2023.sh scripts/evaluate_citylearn2023.py
  bash scripts/run_citylearn2023.sh scripts/evaluate_citylearn2023.py \\
    --results-dir results_ppo_citylearn2023_ft --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _parse_seeds(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _rollout(
    env: Any,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int,
    max_steps: int | None,
) -> list[dict[str, Any]]:
    obs, _ = env.reset(seed=seed)
    infos: list[dict[str, Any]] = []
    steps = 0
    while True:
        action = policy_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        row = dict(info or {})
        row["reward"] = float(reward)
        infos.append(row)
        steps += 1
        if terminated or truncated:
            break
        if max_steps is not None and steps >= max_steps:
            break
    return infos


def _ppo_policy(model: Any) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    return _fn


def _zero_policy(action_dim: int) -> Callable[[np.ndarray], np.ndarray]:
    z = np.zeros(action_dim, dtype=np.float32)

    def _fn(_obs: np.ndarray) -> np.ndarray:
        return z.copy()

    return _fn


def _rbc_policy(raw_env: Any) -> Callable[[np.ndarray], np.ndarray]:
    from citylearn.agents.rbc import BasicRBC

    agent = BasicRBC(raw_env)

    def _fn(obs: np.ndarray) -> np.ndarray:
        # BasicRBC expects the CityLearn observation layout (list / nested).
        cl_obs = raw_env.observations if hasattr(raw_env, "observations") else [obs]
        try:
            action = agent.predict(cl_obs)
        except Exception:
            action = agent.predict([obs.tolist()])
        a = np.asarray(action, dtype=np.float32)
        if a.ndim == 2 and a.shape[0] == 1:
            a = a[0]
        return a.reshape(-1)

    return _fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--schema",
        default="data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json",
    )
    ap.add_argument("--results-dir", default="results_ppo_citylearn2023")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap episode length (default: full CityLearn episode, usually 720).",
    )
    ap.add_argument(
        "--checkpoint-name",
        default="ppo_citylearn2023.zip",
        help="Checkpoint filename under each seed_* directory.",
    )
    ap.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip BasicRBC + zero-action baseline rows.",
    )
    ap.add_argument(
        "--island-shield",
        action="store_true",
        help="Evaluate with the Lane C island action shield active.",
    )
    args = ap.parse_args()

    from stable_baselines3 import PPO

    from sdge_microgrid.citylearn_bridge import make_citylearn_env
    from sdge_microgrid.citylearn_gymnasium import CityLearnGymnasiumEnv
    from sdge_microgrid.citylearn_metrics import summarize_infos

    schema = Path(args.schema)
    if not schema.exists():
        raise SystemExit(f"Missing {schema}")

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    seeds = _parse_seeds(args.seeds)

    rows: list[dict[str, Any]] = []

    def _make_env():
        raw = make_citylearn_env(schema, central_agent=True)
        return raw, CityLearnGymnasiumEnv(raw, island_shield=args.island_shield)

    # --- PPO seeds ---
    for seed in seeds:
        ckpt = results / f"seed_{seed}" / args.checkpoint_name
        if not ckpt.exists():
            print(f"WARNING: missing {ckpt}; skip seed={seed}")
            continue
        raw, env = _make_env()
        model = PPO.load(str(ckpt), device=args.device)
        infos = _rollout(
            env, _ppo_policy(model), seed=seed + 10_000, max_steps=args.max_steps
        )
        summary = summarize_infos(infos)
        summary["policy"] = "ppo_shield" if args.island_shield else "ppo"
        summary["seed"] = float(seed)
        summary["checkpoint"] = str(ckpt)
        rows.append(summary)
        out_json = results / f"metrics_seed_{seed}.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"seed={seed} survival={summary['critical_survival_rate']:.2f}% "
            f"bill=${summary['weekly_net_economic_cost']:.2f} "
            f"island_h={summary['island_hours']:.0f}"
        )
        env.close()

    # --- Baselines (one shared seed for determinism of stochastic outages) ---
    if not args.skip_baseline:
        for name, maker in (
            ("basic_rbc", lambda raw, env: _rbc_policy(raw)),
            ("zero_action", lambda raw, env: _zero_policy(int(np.prod(env.action_space.shape)))),
        ):
            raw, env = _make_env()
            policy = maker(raw, env)
            infos = _rollout(env, policy, seed=10_000, max_steps=args.max_steps)
            summary = summarize_infos(infos)
            summary["policy"] = name
            summary["seed"] = -1.0
            summary["checkpoint"] = ""
            rows.append(summary)
            (results / f"metrics_{name}.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(
                f"baseline={name} survival={summary['critical_survival_rate']:.2f}% "
                f"bill=${summary['weekly_net_economic_cost']:.2f} "
                f"island_h={summary['island_hours']:.0f}"
            )
            env.close()

    # Aggregate PPO mean±std
    ppo_name = "ppo_shield" if args.island_shield else "ppo"
    ppo_rows = [r for r in rows if r.get("policy") == ppo_name]
    if ppo_rows:
        agg = {
            "policy": f"{ppo_name}_mean",
            "seed": -2.0,
            "checkpoint": "",
            "n_seeds": float(len(ppo_rows)),
        }
        for key in (
            "critical_survival_rate",
            "weekly_net_economic_cost",
            "island_hours",
            "mean_reward",
        ):
            vals = np.asarray([r[key] for r in ppo_rows], dtype=np.float64)
            agg[key] = float(vals.mean())
            agg[f"{key}_std"] = float(vals.std(ddof=0))
        rows.append(agg)
        print(
            f"ppo_mean survival={agg['critical_survival_rate']:.2f}±"
            f"{agg['critical_survival_rate_std']:.2f}% "
            f"bill=${agg['weekly_net_economic_cost']:.2f}±"
            f"{agg['weekly_net_economic_cost_std']:.2f}"
        )

    csv_path = results / "comparison.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {csv_path}")

    # Audit multi-seed eval when pointing at FT (or any) results dir.
    if ppo_rows:
        from sdge_microgrid.citylearn_finetune_audit import append_audit

        agg_row = next(
            (r for r in rows if r.get("policy") == f"{ppo_name}_mean"), None
        )
        surv = float(agg_row["critical_survival_rate"]) if agg_row else None
        bill = float(agg_row["weekly_net_economic_cost"]) if agg_row else None
        isl = float(agg_row["island_hours"]) if agg_row else None
        surv_std = (
            float(agg_row.get("critical_survival_rate_std", 0.0)) if agg_row else None
        )
        bill_std = (
            float(agg_row.get("weekly_net_economic_cost_std", 0.0)) if agg_row else None
        )
        notes = f"eval n={len(ppo_rows)}"
        if surv_std is not None:
            notes += f" surv_std={surv_std:.2f} bill_std={bill_std:.2f}"
        baseline_bits = [
            f"{r['policy']} surv={r['critical_survival_rate']:.1f}% bill={r['weekly_net_economic_cost']:.0f}"
            for r in rows
            if r.get("policy") in ("basic_rbc", "zero_action")
        ]
        if baseline_bits:
            notes += "; " + "; ".join(baseline_bits)
        append_audit(
            run_id=f"eval-{results.name}" + ("-shield" if args.island_shield else ""),
            method="eval_shield" if args.island_shield else "eval",
            results_dir=results,
            seeds=",".join(str(int(r["seed"])) for r in ppo_rows),
            steps="—",
            survival=surv,
            bill=bill,
            island_hours=isl,
            notes=notes,
            extra={
                "critical_survival_rate_std": surv_std,
                "weekly_net_economic_cost_std": bill_std,
                "n_seeds": len(ppo_rows),
                "island_shield": bool(args.island_shield),
                "comparison_csv": str(csv_path),
            },
        )
        print("Appended docs/ppo_citylearn_finetune_log.md + audit.jsonl")


if __name__ == "__main__":
    main()
