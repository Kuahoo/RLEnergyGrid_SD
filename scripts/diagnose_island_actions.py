#!/usr/bin/env python3
"""Dump islanded actions for a held-out high-risk start (default 2000).

Usage:
  PYTHONPATH=src python scripts/diagnose_island_actions.py \\
    --results-dir results_ppo_mix --seed 0 --start-hour 2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID
from sdge_microgrid.eval.sb3_policy import make_sb3_policy

from _common import ALGOS, env_kwargs_from_cfg, load_configs, model_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_ppo_mix")
    ap.add_argument("--algo", default="ppo", choices=("ppo", "sac"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-hour", type=int, default=2000)
    ap.add_argument("--scenario", default="highrisk")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--config-base", default="configs/default.yaml")
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument(
        "--no-shield",
        action="store_true",
        help="disable island_survival_shield for raw policy dump",
    )
    args = ap.parse_args()

    path = model_path(args.results_dir, args.algo, args.seed)
    if not path.exists():
        raise SystemExit(f"missing model: {path}")
    model = ALGOS[args.algo].load(str(path), device="cpu")
    policy = make_sb3_policy(model)

    cfg = load_configs(args.config_base, args.config)
    env_kwargs = env_kwargs_from_cfg(cfg)
    if args.no_shield:
        env_kwargs["island_survival_shield"] = False
    data_dir = args.data_dir or cfg.get("data_dir", "data/processed")
    env = gym.make(ENV_ID, data_dir=data_dir, **env_kwargs)
    obs, _ = env.reset(
        seed=args.seed * 10_000 + args.start_hour,
        options={"start_hour": args.start_hour, "scenario": args.scenario},
    )

    rows = []
    while True:
        action = policy(obs)
        obs, reward, term, trunc, info = env.step(action)
        rows.append(info)
        if term or trunc:
            break
    env.close()

    g = np.array([r["g"] for r in rows])
    island = g < 0.5
    ushed = np.array([r["u_shed"] for r in rows])
    ubatt = np.array([r["p_batt"] for r in rows])
    soc = np.array([r["soc"] for r in rows])
    lcrit = np.array([r["l_crit"] for r in rows])

    print(f"model={path}")
    print(f"start_hour={args.start_hour} scenario={args.scenario} hours={len(rows)}")
    print(f"island_hours={int(island.sum())} / {len(rows)}")
    print(
        f"u_shed: mean={ushed.mean():.4f} max={ushed.max():.4f} "
        f"island_mean={ushed[island].mean() if island.any() else float('nan'):.4f}"
    )
    print(
        f"soc: min={soc.min():.3f} island_min={soc[island].min() if island.any() else float('nan'):.3f}"
    )
    print(f"l_crit sum={lcrit.sum():.3f} island_l_crit_sum={lcrit[island].sum():.3f}")
    print(f"p_batt island mean={ubatt[island].mean() if island.any() else float('nan'):.3f}")

    # First 24 island steps (or all if fewer)
    idx = np.flatnonzero(island)[:24]
    print("\nfirst island steps: t  g  rho  soc  u_shed  p_batt  l_crit  p_flex  p_pv")
    for i in idx:
        r = rows[i]
        print(
            f"{i:3d}  {r['g']:.0f}  {r['rho']:.2f}  {r['soc']:.3f}  "
            f"{r['u_shed']:.3f}  {r['p_batt']:+7.3f}  {r['l_crit']:.3f}  "
            f"{r['p_flex']:.2f}  {r['p_pv']:.2f}"
        )

    out = Path(args.results_dir) / "tables" / f"island_diag_seed{args.seed}_h{args.start_hour}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        g=g,
        u_shed=ushed,
        p_batt=ubatt,
        soc=soc,
        l_crit=lcrit,
        rho=np.array([r["rho"] for r in rows]),
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
