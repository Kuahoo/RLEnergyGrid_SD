#!/usr/bin/env python3
"""Build a local CityLearn dataset: Fontana (Challenge 2022) + SDG&E TOU-DR1 + 2023 outages.

Fontana Sierra Crest ZNE homes ship as ``citylearn_challenge_2022_phase_*``.
Challenge 2023 adds stochastic ``ReliabilityMetricsPowerOutage`` (used here as PSPS).
Pricing is overwritten with SDG&E TOU-DR1 from ``sdge_microgrid.constants``.

Examples:
  PYTHONPATH=src python scripts/prepare_citylearn_fontana_sdge.py
  PYTHONPATH=src python scripts/prepare_citylearn_fontana_sdge.py --phase all --smoke
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from sdge_microgrid.constants import C_BUY_ON_PEAK, C_BUY_SUPER_OFF, ON_PEAK_HOURS

# Challenge-2023 reliability defaults (SAIFI / CAIDI) — stochastic islanding ≈ PSPS.
DEFAULT_SAIFI = 1.436
DEFAULT_CAIDI = 331.2

PHASE_DATASETS = {
    "1": "citylearn_challenge_2022_phase_1",
    "2": "citylearn_challenge_2022_phase_2",
    "3": "citylearn_challenge_2022_phase_3",
    "all": "citylearn_challenge_2022_phase_all",
}


def _dataset_root(name: str) -> Path:
    from citylearn.data import DataSet

    schema_path = Path(DataSet().get_dataset(name))
    return schema_path.parent if schema_path.name == "schema.json" else schema_path


def write_sdge_tou_pricing(building_csv: Path, pricing_csv: Path) -> None:
    """Align TOU-DR1 to CityLearn hour column (1=00:00 … 24=23:00)."""
    hours = pd.read_csv(building_csv, usecols=["hour"])["hour"].astype(int) - 1
    prices = [
        C_BUY_ON_PEAK if (int(h) % 24) in ON_PEAK_HOURS else C_BUY_SUPER_OFF for h in hours
    ]
    pd.DataFrame(
        {
            "electricity_pricing": prices,
            "electricity_pricing_predicted_1": prices,
            "electricity_pricing_predicted_2": prices,
            "electricity_pricing_predicted_3": prices,
        }
    ).to_csv(pricing_csv, index=False)


def enable_citylearn_outages(
    schema: dict,
    *,
    saifi: float,
    caidi: float,
    outage_seed: int,
    central_agent: bool,
) -> dict:
    """Turn on Challenge-2023-style stochastic outages; expose power_outage obs."""
    schema = json.loads(json.dumps(schema))  # deep copy
    schema["central_agent"] = bool(central_agent)
    obs = schema.setdefault("observations", {})
    po = obs.setdefault("power_outage", {"active": False, "shared_in_central_agent": False})
    po["active"] = True

    for i, (_name, building) in enumerate(schema["buildings"].items()):
        building["power_outage"] = {
            "simulate_power_outage": True,
            "stochastic_power_outage": True,
            "stochastic_power_outage_model": {
                "type": "citylearn.power_outage.ReliabilityMetricsPowerOutage",
                "attributes": {
                    "saifi": float(saifi),
                    "caidi": float(caidi),
                    "random_seed": int(outage_seed) + i,
                },
            },
        }
    return schema


def prepare(
    out_dir: Path,
    *,
    phase: str = "1",
    saifi: float = DEFAULT_SAIFI,
    caidi: float = DEFAULT_CAIDI,
    outage_seed: int = 2023,
    central_agent: bool = True,
) -> Path:
    try:
        import citylearn  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "CityLearn is required. Install with: pip install 'sdge-microgrid[citylearn]' "
            "or: pip install CityLearn"
        ) from exc

    if phase not in PHASE_DATASETS:
        raise ValueError(f"phase must be one of {list(PHASE_DATASETS)}")

    src_name = PHASE_DATASETS[phase]
    src = _dataset_root(src_name)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir)

    buildings = sorted(out_dir.glob("Building_*.csv"))
    if not buildings:
        raise FileNotFoundError(f"No Building_*.csv under {out_dir}")
    write_sdge_tou_pricing(buildings[0], out_dir / "pricing.csv")

    schema_path = out_dir / "schema.json"
    schema = json.loads(schema_path.read_text())
    schema = enable_citylearn_outages(
        schema,
        saifi=saifi,
        caidi=caidi,
        outage_seed=outage_seed,
        central_agent=central_agent,
    )
    schema["_sdge_provenance"] = {
        "base_dataset": src_name,
        "site": "Fontana, CA Sierra Crest ZNE (CityLearn Challenge 2022)",
        "pricing": "SDG&E TOU-DR1 (C_BUY_ON_PEAK / C_BUY_SUPER_OFF, ON_PEAK_HOURS)",
        "outages": "CityLearn ReliabilityMetricsPowerOutage (Challenge 2023 model) as PSPS",
        "saifi": saifi,
        "caidi": caidi,
        "outage_seed": outage_seed,
    }
    schema_path.write_text(json.dumps(schema, indent=4) + "\n")

    meta = {
        "schema": str(schema_path),
        "base_dataset": src_name,
        "n_buildings": len(buildings),
        "pricing": "SDG&E TOU-DR1",
        "outage_model": "citylearn.power_outage.ReliabilityMetricsPowerOutage",
        "saifi": saifi,
        "caidi": caidi,
    }
    (out_dir / "PROVENANCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote CityLearn Fontana+SDG&E dataset → {out_dir}")
    print(f"  base={src_name} buildings={len(buildings)} TOU=DR1 outages=ReliabilityMetrics")
    return schema_path


def smoke(schema_path: Path, steps: int = 48) -> None:
    from sdge_microgrid.citylearn_bridge import (
        make_citylearn_env,
        outage_hours,
        sample_action,
    )

    # Full-year env: reliability outages are sparse (~SAIFI events / year).
    env_year = make_citylearn_env(schema_path)
    env_year.reset()
    yearly_outages = outage_hours(env_year)
    env_year.close()

    env = make_citylearn_env(schema_path, simulation_end_time_step=steps)
    obs, _info = env.reset()
    prices = {
        round(float(p), 3)
        for p in env.buildings[0].pricing.electricity_pricing[:24]
    }
    expected = {round(C_BUY_ON_PEAK, 3), round(C_BUY_SUPER_OFF, 3)}
    if prices != expected:
        raise AssertionError(f"TOU mismatch: saw {prices}, expected {expected}")

    for _ in range(steps - 1):
        obs, _r, term, trunc, _info = env.step(sample_action(env))
        if term or trunc:
            break
    print(
        f"Smoke OK: obs_dim={len(obs[0]) if isinstance(obs, list) else len(obs)} "
        f"prices={sorted(prices)} yearly_outage_hours/building={yearly_outages}"
    )
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        default="data/raw/citylearn_fontana_sdge",
        help="output dataset directory (gitignored under data/raw/)",
    )
    ap.add_argument(
        "--phase",
        default="1",
        choices=list(PHASE_DATASETS),
        help="Fontana Challenge 2022 phase (1=5 buildings, all=17)",
    )
    ap.add_argument("--saifi", type=float, default=DEFAULT_SAIFI)
    ap.add_argument("--caidi", type=float, default=DEFAULT_CAIDI)
    ap.add_argument("--outage-seed", type=int, default=2023)
    ap.add_argument("--decentralized", action="store_true", help="central_agent=False")
    ap.add_argument("--smoke", action="store_true", help="reset/step CityLearnEnv after build")
    args = ap.parse_args()

    schema = prepare(
        Path(args.out),
        phase=args.phase,
        saifi=args.saifi,
        caidi=args.caidi,
        outage_seed=args.outage_seed,
        central_agent=not args.decentralized,
    )
    if args.smoke:
        smoke(schema)


if __name__ == "__main__":
    main()
