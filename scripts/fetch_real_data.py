#!/usr/bin/env python3
"""Fetch / stage San Diego PV + load CSVs into data/raw/ for build_real_processed.py.

Preferred (true PVWatts):
  export NREL_API_KEY=...   # https://developer.nrel.gov/signup/
  PYTHONPATH=src python scripts/fetch_real_data.py

Time-crunch / offline TIDE (no API key yet):
  PYTHONPATH=src python scripts/fetch_real_data.py --proxy
  # Writes PVWatts- and OpenEI-shaped CSVs so the real preprocess path runs now.
  # Replace with API/OpenEI downloads when keys/files are available.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from sdge_microgrid.constants import P_PV_MAX

RAW = Path("data/raw")
PV_OUT = RAW / "pvwatts_sandiego.csv"
LOAD_OUT = RAW / "openei_residential.csv"

LAT, LON = 32.7157, -117.1611
YEAR_HOURS = 8760


def fetch_pvwatts(api_key: str, out: Path, *, system_capacity_kw: float = 8.0) -> Path:
    params = {
        "api_key": api_key,
        "lat": LAT,
        "lon": LON,
        "system_capacity": system_capacity_kw,
        "azimuth": 180,
        "tilt": 20,
        "array_type": 1,
        "module_type": 0,
        "losses": 14,
        "timeframe": "hourly",
        "format": "json",
    }
    url = "https://developer.nrel.gov/api/pvwatts/v8.json?" + urllib.parse.urlencode(params)
    print(f"Fetching PVWatts v8 for ({LAT},{LON}) …")
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    if data.get("errors"):
        raise RuntimeError(f"PVWatts errors: {data['errors']}")
    ac_w = np.asarray(data["outputs"]["ac"], dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"AC System Output (W)": ac_w}).to_csv(out, index=False)
    print(f"Wrote {out} (n={len(ac_w)}, peak_kW={ac_w.max()/1000:.2f})")
    return out


def write_proxy_pvwatts(out: Path, seed: int = 0) -> Path:
    """San Diego–like hourly PV in PVWatts CSV schema (for crunch / offline)."""
    rng = np.random.default_rng(seed)
    hod = np.arange(YEAR_HOURS) % 24
    # Clear-sky-ish half sine, peak near P_PV_MAX kW → store as W
    solar_kw = np.clip(np.sin((hod - 6) / 24 * 2 * np.pi) * P_PV_MAX, 0.0, P_PV_MAX)
    solar_kw = solar_kw * (0.75 + 0.25 * rng.random(YEAR_HOURS))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"AC System Output (W)": solar_kw * 1000.0}).to_csv(out, index=False)
    print(f"Wrote PROXY PVWatts-shaped CSV {out} (replace via NREL_API_KEY when possible)")
    return out


def write_openei_shaped_load(out: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    hod = np.arange(YEAR_HOURS) % 24
    interior_lights = 0.3 + 0.4 * ((hod >= 18) & (hod <= 23)) + 0.05 * rng.random(YEAR_HOURS)
    interior_equip = 0.5 + 0.2 * rng.random(YEAR_HOURS)
    heating = 0.4 * ((hod < 7) | (hod > 20)) * (0.5 + 0.5 * rng.random(YEAR_HOURS))
    cooling = 1.5 * ((hod >= 12) & (hod <= 20)) * (0.4 + 0.6 * rng.random(YEAR_HOURS))
    water = 0.3 + 0.5 * ((hod >= 6) & (hod <= 9)) + 0.4 * ((hod >= 18) & (hod <= 21))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "InteriorLights": interior_lights,
            "InteriorEquipment": interior_equip,
            "Heating": heating,
            "Cooling": cooling,
            "WaterHeating": water,
        }
    ).to_csv(out, index=False)
    print(f"Wrote OpenEI-shaped load CSV {out}")
    return out


def try_download(url: str, out: Path) -> bool:
    try:
        print(f"Downloading {url}")
        out.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, out)
        print(f"Wrote {out}")
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError) as exc:
        print(f"Download failed: {exc}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-key", default=os.environ.get("NREL_API_KEY", ""))
    ap.add_argument(
        "--proxy",
        action="store_true",
        help="skip API; write PVWatts/OpenEI-shaped CSVs so the pipeline can run now",
    )
    ap.add_argument("--load-url", default="")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if args.proxy or not args.api_key:
        if not args.api_key and not args.proxy:
            print(
                "NREL_API_KEY unset — using --proxy CSVs. "
                "Re-run with a key for true PVWatts: https://developer.nrel.gov/signup/"
            )
        write_proxy_pvwatts(PV_OUT)
    else:
        try:
            fetch_pvwatts(args.api_key, PV_OUT)
        except (urllib.error.URLError, RuntimeError, TimeoutError) as exc:
            print(f"PVWatts fetch failed ({exc}); falling back to proxy PV CSV")
            write_proxy_pvwatts(PV_OUT)

    if args.load_url:
        if not try_download(args.load_url, LOAD_OUT):
            write_openei_shaped_load(LOAD_OUT)
    else:
        write_openei_shaped_load(LOAD_OUT)

    print("Next: PYTHONPATH=src python scripts/build_real_processed.py")


if __name__ == "__main__":
    main()
