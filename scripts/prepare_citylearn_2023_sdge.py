#!/usr/bin/env python3
"""Prepare official CityLearn Challenge 2023 dataset with SDG&E TOU-DR1 pricing.

Official stack (see https://www.citylearn.net/references.html):
  pip install 'CityLearn==2.1b12'
  Dataset: The CityLearn Challenge 2023
    DOI: https://doi.org/10.18738/T8/SXFWTI
    (also cached by CityLearn>=2.x as citylearn_challenge_2023_phase_*)

Keeps Challenge-2023 stochastic power outages as PSPS; only overwrites pricing.csv
with SDG&E TOU-DR1 from ``sdge_microgrid.constants``.

Examples:
  PYTHONPATH=src python scripts/prepare_citylearn_2023_sdge.py --smoke
  PYTHONPATH=src python scripts/prepare_citylearn_2023_sdge.py --phase phase_2_local_evaluation
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

# Import constants module by path so Challenge-2023 venvs need not install gymnasium.
import importlib.util

_CONST_PATH = Path(__file__).resolve().parents[1] / "src" / "sdge_microgrid" / "constants.py"
_spec = importlib.util.spec_from_file_location("sdge_microgrid_constants", _CONST_PATH)
_constants = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_constants)
C_BUY_ON_PEAK = _constants.C_BUY_ON_PEAK
C_BUY_SUPER_OFF = _constants.C_BUY_SUPER_OFF
ON_PEAK_HOURS = _constants.ON_PEAK_HOURS

DATAVERSE_DOI = "https://doi.org/10.18738/T8/SXFWTI"
CITYLEARN_PIN = "2.1b12"

PHASE_ALIASES = {
    "1": "citylearn_challenge_2023_phase_1",
    "phase_1": "citylearn_challenge_2023_phase_1",
    "2": "citylearn_challenge_2023_phase_2_local_evaluation",
    "phase_2": "citylearn_challenge_2023_phase_2_local_evaluation",
    "phase_2_local_evaluation": "citylearn_challenge_2023_phase_2_local_evaluation",
    "phase_2_online_1": "citylearn_challenge_2023_phase_2_online_evaluation_1",
    "phase_2_online_2": "citylearn_challenge_2023_phase_2_online_evaluation_2",
    "phase_2_online_3": "citylearn_challenge_2023_phase_2_online_evaluation_3",
    "3": "citylearn_challenge_2023_phase_3_1",
    "phase_3": "citylearn_challenge_2023_phase_3_1",
    "phase_3_1": "citylearn_challenge_2023_phase_3_1",
    "phase_3_2": "citylearn_challenge_2023_phase_3_2",
    "phase_3_3": "citylearn_challenge_2023_phase_3_3",
}


def resolve_phase(phase: str) -> str:
    key = phase.strip()
    if key in PHASE_ALIASES:
        return PHASE_ALIASES[key]
    if key.startswith("citylearn_challenge_2023_"):
        return key
    raise ValueError(
        f"Unknown phase {phase!r}. Use one of: {sorted(PHASE_ALIASES)} "
        "or a full citylearn_challenge_2023_* name."
    )


def _dataset_root_from_citylearn(name: str) -> Path:
    """Resolve dataset directory via installed CityLearn DataSet API (2.x or 3.x)."""
    from citylearn.data import DataSet

    ds = DataSet()
    if hasattr(ds, "get_dataset"):
        schema_path = Path(ds.get_dataset(name))
        return schema_path.parent if schema_path.name == "schema.json" else schema_path

    # CityLearn 2.1b12: get_schema + copy into a temp-ish cache path
    if hasattr(DataSet, "get_schema"):
        schema = DataSet.get_schema(name)
        if not isinstance(schema, dict):
            raise RuntimeError(f"Unexpected get_schema return type: {type(schema)}")
        # 2.1b12 stores files next to schema root_directory when present
        root = schema.get("root_directory")
        if root:
            return Path(root)
        # Fallback: materialize via copy() if available
        if hasattr(DataSet, "copy"):
            dest = Path.home() / ".cache" / "citylearn" / "challenge_2023" / name
            dest.mkdir(parents=True, exist_ok=True)
            DataSet.copy(name, dest)
            return dest
        raise RuntimeError(
            f"CityLearn {CITYLEARN_PIN} could not locate files for {name}. "
            f"Download the Dataverse bundle ({DATAVERSE_DOI}) and pass --src."
        )

    raise RuntimeError("Unsupported CityLearn DataSet API")


def _fallback_cache_roots(name: str) -> list[Path]:
    """Prefer bundled / Dataverse extracts; CityLearn≥3 caches need conversion."""
    repo_raw = Path("data/raw")
    home = Path.home() / ".cache" / "citylearn"
    return [
        Path("data/citylearn_challenge_2023_phase_2_local_evaluation"),  # committed bundle
        repo_raw / "citylearn_challenge_2023_official",
        repo_raw / name,
        home / "challenge_2023" / name,
        home / "v3.9.3" / "datasets" / name,
        home / "datasets" / name,
        home / name,
    ]


def locate_source(name: str, src: Path | None) -> Path:
    if src is not None:
        root = src if src.is_dir() else src.parent
        if not (root / "schema.json").exists():
            raise FileNotFoundError(f"No schema.json under {root}")
        return root

    bundled = Path("data/citylearn_challenge_2023_phase_2_local_evaluation")
    if name.endswith("phase_2_local_evaluation") and (bundled / "schema.json").exists():
        print(f"Using committed Challenge-2023 bundle at {bundled}")
        return bundled

    official = Path("data/raw/citylearn_challenge_2023_official")
    if name.endswith("phase_2_local_evaluation") and (official / "schema.json").exists():
        print(f"Using official Dataverse extract at {official}")
        return official

    for cand in _fallback_cache_roots(name):
        if cand in (bundled, official):
            continue
        if (cand / "schema.json").exists() and (
            any(cand.glob("Building_*.tab")) or any(cand.glob("Building_*.csv"))
        ):
            print(f"Using dataset at {cand}")
            return cand

    try:
        return _dataset_root_from_citylearn(name)
    except Exception as first_exc:  # noqa: BLE001
        raise SystemExit(
            f"Could not load {name} via CityLearn ({first_exc}).\n"
            f"Install official stack: pip install 'CityLearn=={CITYLEARN_PIN}'\n"
            f"Or download Dataverse dataset {DATAVERSE_DOI} into "
            f"data/raw/citylearn_challenge_2023_official and re-run."
        )


def _hour_series(building_csv: Path) -> pd.Series:
    df = pd.read_csv(building_csv)
    for col in ("Hour", "hour"):
        if col in df.columns:
            return df[col].astype(int)
    raise KeyError(f"No Hour/hour column in {building_csv}")


def write_sdge_tou_pricing(building_csv: Path, pricing_csv: Path) -> None:
    """Align TOU-DR1 to CityLearn hour column (1=00:00 … 24=23:00).

    Writes Challenge-2023 / CityLearn==2.1b12 pricing headers (positional load).
    """
    hours = _hour_series(building_csv) - 1
    prices = [
        C_BUY_ON_PEAK if (int(h) % 24) in ON_PEAK_HOURS else C_BUY_SUPER_OFF for h in hours
    ]
    pd.DataFrame(
        {
            "Electricity Pricing [$/kWh]": prices,
            "6h Prediction Electricity Pricing [$/kWh]": prices,
            "12h Prediction Electricity Pricing [$/kWh]": prices,
            "24h Prediction Electricity Pricing [$/kWh]": prices,
        }
    ).to_csv(pricing_csv, index=False)


def materialize_csvs(out_dir: Path) -> list[Path]:
    """Convert Dataverse .tab files to .csv for schema paths; keep column order."""
    for tab in out_dir.glob("*.tab"):
        df = pd.read_csv(tab, sep="\t")
        df.to_csv(tab.with_suffix(".csv"), index=False)
    buildings = sorted(out_dir.glob("Building_*.csv"))
    if not buildings:
        raise FileNotFoundError(f"No Building_*.csv under {out_dir}")
    return buildings


def _is_snake_case_building(df: pd.DataFrame) -> bool:
    cols = set(df.columns)
    return "non_shiftable_load" in cols or "indoor_dry_bulb_temperature" in cols


def convert_snake_case_csvs_for_21b12(out_dir: Path) -> None:
    """Rewrite CityLearn≥3 snake_case CSVs to 2.1b12 positional layout.

    2.1b12 loads with ``EnergySimulation(*df.values.T)``. Modern caches include
    both cooling and heating setpoints, which shifts ``hvac_mode`` and crashes.
    """
    for path in sorted(out_dir.glob("Building_*.csv")):
        df = pd.read_csv(path)
        if not _is_snake_case_building(df):
            continue
        # Drop heating setpoint so set_point + hvac_mode align with 2.1b12 args.
        if "indoor_dry_bulb_temperature_heating_set_point" in df.columns:
            if "indoor_dry_bulb_temperature_cooling_set_point" in df.columns:
                df = df.rename(
                    columns={
                        "indoor_dry_bulb_temperature_cooling_set_point": (
                            "indoor_dry_bulb_temperature_set_point"
                        )
                    }
                )
            df = df.drop(columns=["indoor_dry_bulb_temperature_heating_set_point"])
        # Ensure optional power_outage column exists (zeros) if missing.
        if "power_outage" not in df.columns and "hvac_mode" in df.columns:
            pass  # fine — 2.1b12 fills zeros
        df.to_csv(path, index=False)
        print(f"Converted snake_case building CSV for 2.1b12: {path.name}")

    # Weather: snake_case predicted_1/2/3 is already positional-compatible; leave as-is.
    carbon = out_dir / "carbon_intensity.csv"
    if carbon.exists():
        cdf = pd.read_csv(carbon)
        if "kg_CO2/kWh" not in cdf.columns:
            # CityLearn≥3 uses carbon_intensity; 2.1b12 indexes kg_CO2/kWh by name.
            col = "carbon_intensity" if "carbon_intensity" in cdf.columns else cdf.columns[0]
            cdf = cdf.rename(columns={col: "kg_CO2/kWh"})
            cdf.to_csv(carbon, index=False)
            print("Renamed carbon column → kg_CO2/kWh for CityLearn==2.1b12")


def normalize_schema_dynamics_for_21b12(schema: dict) -> dict:
    """CityLearn≥3 may ship flat ``dynamics``; 2.1b12 expects cooling/heating keys."""
    schema = json.loads(json.dumps(schema))
    for _name, building in schema.get("buildings", {}).items():
        dyn = building.get("dynamics")
        if not isinstance(dyn, dict):
            continue
        if "cooling" in dyn and "heating" in dyn:
            continue
        if "type" not in dyn:
            continue
        attrs = dict(dyn.get("attributes") or {})
        names = list(attrs.get("input_observation_names") or [])
        names = [
            (
                "indoor_dry_bulb_temperature_set_point"
                if n
                in (
                    "indoor_dry_bulb_temperature_cooling_set_point",
                    "indoor_dry_bulb_temperature_heating_set_point",
                )
                else n
            )
            for n in names
        ]
        attrs["input_observation_names"] = names
        cool_attrs = json.loads(json.dumps(attrs))
        heat_attrs = json.loads(json.dumps(attrs))
        # Match demand channel to mode.
        cool_names = [
            "cooling_demand" if n == "heating_demand" else n
            for n in cool_attrs.get("input_observation_names", [])
        ]
        heat_names = [
            "heating_demand" if n == "cooling_demand" else n
            for n in heat_attrs.get("input_observation_names", [])
        ]
        cool_attrs["input_observation_names"] = cool_names
        heat_attrs["input_observation_names"] = heat_names
        building["dynamics"] = {
            "cooling": {"type": dyn["type"], "attributes": cool_attrs},
            "heating": {"type": dyn["type"], "attributes": heat_attrs},
        }
        print(f"Normalized dynamics → cooling/heating for {_name}")
    return schema


def prepare(
    out_dir: Path,
    *,
    phase: str = "phase_2_local_evaluation",
    src: Path | None = None,
    central_agent: bool | None = None,
) -> Path:
    name = resolve_phase(phase)
    source = locate_source(name, src)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(source, out_dir)

    buildings = materialize_csvs(out_dir)
    convert_snake_case_csvs_for_21b12(out_dir)
    buildings = sorted(out_dir.glob("Building_*.csv"))
    write_sdge_tou_pricing(buildings[0], out_dir / "pricing.csv")

    schema_path = out_dir / "schema.json"
    schema = json.loads(schema_path.read_text())
    schema = normalize_schema_dynamics_for_21b12(schema)

    # Official 2023 already enables ReliabilityMetricsPowerOutage — keep as PSPS.
    if central_agent is not None:
        schema["central_agent"] = bool(central_agent)
    else:
        # PPO wrapper expects a single central obs/action space.
        schema["central_agent"] = True

    # Ensure power_outage observation is active (Challenge 2023 default).
    obs = schema.setdefault("observations", {})
    po = obs.setdefault("power_outage", {"active": True, "shared_in_central_agent": False})
    po["active"] = True

    for _name, building in schema["buildings"].items():
        po_cfg = building.setdefault("power_outage", {})
        po_cfg.setdefault("simulate_power_outage", True)
        po_cfg.setdefault("stochastic_power_outage", True)
        # Point energy_simulation at .csv if schema still says .tab
        es = building.get("energy_simulation", "")
        if isinstance(es, str) and es.endswith(".tab"):
            building["energy_simulation"] = es.replace(".tab", ".csv")
        if building.get("pricing", "").endswith(".tab"):
            building["pricing"] = "pricing.csv"

    schema["_sdge_provenance"] = {
        "challenge": "CityLearn Challenge 2023",
        "citylearn_pin": CITYLEARN_PIN,
        "base_dataset": name,
        "dataverse": DATAVERSE_DOI,
        "pricing": "SDG&E TOU-DR1 overwrite (C_BUY_ON_PEAK / C_BUY_SUPER_OFF)",
        "outages": "Official Challenge 2023 ReliabilityMetricsPowerOutage (kept as PSPS)",
    }
    schema_path.write_text(json.dumps(schema, indent=4) + "\n")

    meta = {
        "schema": str(schema_path),
        "base_dataset": name,
        "citylearn": CITYLEARN_PIN,
        "dataverse": DATAVERSE_DOI,
        "n_buildings": len(schema["buildings"]),
        "pricing": "SDG&E TOU-DR1",
        "outages": "Challenge 2023 stochastic power outage (unchanged)",
    }
    (out_dir / "PROVENANCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote Challenge 2023 + SDG&E TOU dataset → {out_dir}")
    print(f"  base={name} buildings={meta['n_buildings']} CityLearn=={CITYLEARN_PIN}")
    return schema_path


def smoke(schema_path: Path, steps: int = 48) -> None:
    from sdge_microgrid.citylearn_bridge import (
        make_citylearn_env,
        outage_hours,
        sample_action,
    )

    def _reset(env):
        """CityLearn==2.1b12 returns obs only; Gymnasium-style returns (obs, info)."""
        out = env.reset()
        return out if not isinstance(out, tuple) else out[0]

    def _step(env, action):
        out = env.step(action)
        # gym: obs, reward, done, info  |  gymnasium: obs, reward, term, trunc, info
        if len(out) == 4:
            obs, reward, done, info = out
            return obs, reward, done, False, info
        return out

    env_full = make_citylearn_env(schema_path)
    _reset(env_full)
    yearly = outage_hours(env_full)
    prices = {
        round(float(p), 3)
        for p in env_full.buildings[0].pricing.electricity_pricing[:24]
    }
    expected = {round(C_BUY_ON_PEAK, 3), round(C_BUY_SUPER_OFF, 3)}
    if not prices.issubset(expected):
        raise AssertionError(f"TOU mismatch: saw {prices}, expected subset of {expected}")

    # CityLearn==2.1b12 outage model requires integer day counts in the window.
    n_steps = max(24, (int(steps) // 24) * 24)
    end = n_steps - 1  # inclusive end → exactly n_steps hours
    env = make_citylearn_env(schema_path, simulation_end_time_step=end)
    obs = _reset(env)
    for _ in range(n_steps - 1):
        obs, _r, term, trunc, _info = _step(env, sample_action(env))
        if term or trunc:
            break
    dim = len(obs[0]) if isinstance(obs, list) else len(obs)
    print(
        f"Smoke OK: obs_dim={dim} prices_seen={sorted(prices)} "
        f"outage_hours/building={yearly}"
    )
    env.close()
    env_full.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        default="data/raw/citylearn_challenge_2023_sdge",
        help="output dataset directory (gitignored under data/raw/)",
    )
    ap.add_argument(
        "--phase",
        default="phase_2_local_evaluation",
        help="Challenge 2023 phase alias or full dataset name",
    )
    ap.add_argument(
        "--src",
        type=Path,
        default=None,
        help="Optional local Dataverse extract / schema directory",
    )
    ap.add_argument(
        "--central-agent",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override schema central_agent (default: leave Challenge value)",
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    schema = prepare(
        Path(args.out),
        phase=args.phase,
        src=args.src,
        central_agent=args.central_agent,
    )
    if args.smoke:
        smoke(schema)


if __name__ == "__main__":
    main()
