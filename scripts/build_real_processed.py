#!/usr/bin/env python3
"""Build data/processed_real/ from NREL PVWatts + OpenEI CSVs (+ synthetic ρ).

Examples:
  PYTHONPATH=src python scripts/build_real_processed.py \\
    --pv data/raw/pvwatts_sandiego.csv \\
    --load data/raw/openei_residential.csv

  # After fetch helper:
  PYTHONPATH=src python scripts/fetch_real_data.py && \\
  PYTHONPATH=src python scripts/build_real_processed.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sdge_microgrid.data.preprocess import (
    preprocess_openei_residential,
    preprocess_pvwatts,
)
from sdge_microgrid.data.synthetic import BURST_HOURS, BURST_STARTS, save_processed

YEAR_HOURS = 8760


def _fit_year(arr: np.ndarray, name: str) -> np.ndarray:
    """Force length 8760: truncate or tile-pad with a clear warning."""
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size == YEAR_HOURS:
        return x
    if x.size > YEAR_HOURS:
        print(f"WARNING: {name} has {x.size} rows; truncating to {YEAR_HOURS}")
        return x[:YEAR_HOURS].copy()
    reps = int(np.ceil(YEAR_HOURS / x.size))
    print(f"WARNING: {name} has {x.size} rows; tiling to {YEAR_HOURS}")
    return np.tile(x, reps)[:YEAR_HOURS].copy()


def make_synthetic_rho(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rho_normal = rng.uniform(0.0, 0.05, size=YEAR_HOURS)
    rho_highrisk = rho_normal.copy()
    for start in BURST_STARTS:
        end = min(YEAR_HOURS, start + BURST_HOURS)
        rho_highrisk[start:end] = rng.uniform(0.4, 0.95, size=end - start)
    return rho_normal.astype(np.float64), rho_highrisk.astype(np.float64)


def build(
    pv_csv: Path,
    load_csv: Path,
    out_dir: Path,
    *,
    rho_seed: int = 42,
) -> dict[str, np.ndarray]:
    if not pv_csv.exists():
        raise FileNotFoundError(f"Missing PV CSV: {pv_csv}")
    if not load_csv.exists():
        raise FileNotFoundError(f"Missing load CSV: {load_csv}")

    pv = _fit_year(preprocess_pvwatts(pv_csv), "pv")
    pcrit, pflex = preprocess_openei_residential(load_csv)
    pcrit = _fit_year(pcrit, "pcrit")
    pflex = _fit_year(pflex, "pflex")
    rho_normal, rho_highrisk = make_synthetic_rho(rho_seed)

    traces = {
        "pv": pv,
        "pcrit": pcrit,
        "pflex": pflex,
        "rho_normal": rho_normal,
        "rho_highrisk": rho_highrisk,
    }
    save_processed(out_dir, traces)
    print(f"Wrote real-data traces to {out_dir}")
    for k, v in traces.items():
        print(f"  {k:12s} mean={v.mean():7.3f} max={v.max():7.3f} n={v.size}")
    return traces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pv", default="data/raw/pvwatts_sandiego.csv")
    ap.add_argument("--load", default="data/raw/openei_residential.csv")
    ap.add_argument("--out", default="data/processed_real")
    ap.add_argument("--rho-seed", type=int, default=42)
    args = ap.parse_args()
    build(Path(args.pv), Path(args.load), Path(args.out), rho_seed=args.rho_seed)


if __name__ == "__main__":
    main()
