# Plan — Switch Training / Eval to Real San Diego Data

**Date:** 2026-12-08  
**Owner:** Lane A (data) + C/D (retrain after swap)  
**Status:** In progress — OpenEI Miramar load + CAISO EMS SDGE load obtained; PV still proxy (NREL developer/PVWatts hosts fail DNS here); ρ synthetic (Option A); TOU hardcoded  
**Goal:** Train/eval on **measured or published** San Diego / California traces for every env exogenous input; keep **synthetic** only for CI / offline unit tests and (v1) ρ if needed.

### Crunch entrypoints
- `scripts/fetch_real_data.py` (`--proxy` if no `NREL_API_KEY` / NREL unreachable)
- `scripts/build_real_processed.py` → `data/processed_real/`
- `DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_mix_real_parallel.sh 0,2,3,6,7`
- Notebook: `notebooks/tide_real_data_parallel_train.ipynb`

---

## 1. Current state (2026-12-08)

| Env input | File / mechanism | Status |
|---|---|---|
| `pcrit` / `pflex` | `data/raw/openei_residential.csv` → `processed_real/` | **Real OpenEI** — San Diego Miramar NAS TMY3 BASE |
| Aggregate CA load (optional) | `data/raw/caiso/historical_ems_hourly_load_2023.xlsx` | **Real CAISO** — includes `SDGE` column, 8760 h |
| `pv` | `data/raw/pvwatts_sandiego.csv` | **Proxy** — NREL API/UI hosts do not resolve here |
| `rho_*` | built in `build_real_processed.py` | **Synthetic** Option A |
| Buy price `c_buy` | env constants (TOU-DR1) | **Published tariff** (not a trace file) |
| Grid `g_t` | Markov driven by ρ | Derived (not downloaded) |

Default/synthetic path still uses `data/processed/` for pytest.

Env / SB3 already read `data_dir` (`pv`, `pcrit`, `pflex`, `rho_normal`, `rho_highrisk`). Swapping arrays does **not** require env API changes — but eval start hours / hypothesis numbers change → **retrain**.

---

## 2. Source matrix (every exogenous input)

Every channel the MDP needs must have a **primary** source and a **fallback**. Prefer San Diego–specific when available; California system data is allowed when home-scale series are blocked.

### 2.1 Critical + flexible load (`pcrit`, `pflex`)

| Role | Source | URL / location | Notes |
|---|---|---|---|
| **Primary (home end-use)** | OpenEI Residential Load Data — EnergyPlus TMY3 output | Parent: https://openei.org/datasets/files/961/pub/ | **Verified obtainable** (browser; shell DNS to openei may fail) |
| Chosen file | Miramar NAS BASE | https://openei.org/datasets/files/961/pub/RESIDENTIAL_LOAD_DATA_E_PLUS_OUTPUT/BASE/USA_CA_San.Diego-Miramar.NAS.722930_TMY3_BASE.csv | Save as `data/raw/openei_residential.csv` |
| Alt SD stations (same BASE/) | Lindbergh `722900`, Montgomery `722903`, North Island `722906` | Same BASE directory | Flat CSVs under `BASE/` / `HIGH/` / `LOW/` — **not** a city folder |
| Alt intensity | `…/HIGH/` or `…/LOW/` same station names | Same dataset tree | Sensitivity |
| Parser | `preprocess_openei_residential` | `src/sdge_microgrid/data/preprocess.py` | Crit ≈ Interior\* / Lighting; Flex ≈ Heating / Cooling / Water\* (includes gas columns today) |
| **Optional shape prior** | CAISO Historical EMS Hourly Load | https://www.caiso.com/library/historical-ems-hourly-load | **Verified downloadable** from this env |
| Example file | 2023 full year | https://www.caiso.com/documents/historicalemshourlyloadfor2023.xlsx → `data/raw/caiso/` | Columns: `Date, HR, PGE, SCE, SDGE, VEA, CAISO` — **8760 rows**; `SDGE` is utility-area MW |
| How to use CAISO for home env | Scale `SDGE` to residential kW ceiling; split with OpenEI **ratios** `pcrit/(pcrit+pflex)` hourly | — | CAISO alone has **no** crit/flex split |

**Not used as primary home load:** SDG&E AMI / Green Button (account-only), feeder data (restricted).

### 2.2 PV generation (`pv`)

| Role | Source | URL / location | Notes |
|---|---|---|---|
| **Primary (rooftop)** | NREL PVWatts hourly AC | UI: https://pvwatts.nrel.gov/ (or https://pvwatts.nlr.gov/) | Location San Diego / Miramar lat-lon; ~8 kW; download Hourly CSV → `data/raw/pvwatts_sandiego.csv` |
| Primary API | PVWatts v8 | https://developer.nrel.gov/api/pvwatts/v8.json + key from https://developer.nrel.gov/signup/ | **Blocked here** — `developer.nrel.gov` / `pvwatts.nrel.gov` DNS fail |
| Key file (local only) | `apiKey.md` | gitignored / do not commit | Used by `scripts/fetch_real_data.py` when API reachable |
| Parser | `preprocess_pvwatts` | expects `AC System Output (W)` | Scales to `P_PV_MAX` |
| **Fallback A (proxy)** | `fetch_real_data.py --proxy` | local generator | Clear-sky-ish sine — **not** real; current file on disk |
| **Fallback B (CA real solar)** | CAISO renewables / Today’s Outlook / OASIS | https://www.caiso.com/todays-outlook/supply ; OASIS https://oasis.caiso.com/ | System solar MW — scale to `P_PV_MAX`. OASIS UI may require login; confirm API/report export before relying |
| **Fallback C** | OEDI Solar-to-Grid (LBNL) hourly UPV/DPV | https://data.openei.org/submissions/4503 | County/project hourly 2012–2020; large zip; San Diego county DPV possible |

**Acceptance for “real PV”:** replace proxy CSV with PVWatts hourly **or** scaled CAISO/OEDI solar; rebuild `processed_real/pv.npy`.

### 2.3 Outage hazard (`rho_normal`, `rho_highrisk`)

Real PV/load do **not** include PSPS risk. Sources:

| Option | Source | URL / location | Notes |
|---|---|---|---|
| **A — v1 default** | Synthetic bursts in `build_real_processed.py` / `synthetic.py` | same calendar starts as CI (`BURST_STARTS`) | Document in paper: hazard synthetic |
| **B — event-derived** | SDG&E / CPUC PSPS event history + dates | https://www.sdge.com/ (PSPS / wildfire safety); CPUC PSPS reports | Map event windows → ρ≈high; else low. Not continuous measured ρ |
| **B′ — weather proxy** | NWS Red Flag / fire weather; RAWS / MesoWest | https://www.weather.gov/ ; https://mesowest.utah.edu/ | Wind/RH → 0–1 hazard; align to 8760 |
| **C — hybrid** | B when events exist else A | — | Extra code path |

**Plan default: Option A** until a B pipeline lands. Do **not** claim PSPS is measured under A.

### 2.4 Energy prices (`c_buy`, `c_sell`)

| Role | Source | URL / location | Notes |
|---|---|---|---|
| **Primary (residential)** | SDG&E TOU-DR1 schedule in code | `src/sdge_microgrid/constants.py` / env | On-peak hours {16..20} ≈ $0.691/kWh; else ≈ $0.374; `c_sell≈0.05` — **published tariff**, not OpenEI |
| Tariff docs | SDG&E rate sheets | https://www.sdge.com/ | Update constants if tariff changes; no hourly CSV required for v1 |
| Optional wholesale experiment | CAISO OASIS LMPs | https://oasis.caiso.com/ | Only if problem redefined as wholesale; not default |

Prices are **not** missing a download for v1 — they are sourced from the published SDG&E TOU schedule already in the env.

### 2.5 Grid availability (`g_t`)

| Role | Source | Notes |
|---|---|---|
| Derived | Markov / chain stepped from ρ inside env | No external file. “Realer” only if ρ is event-derived (Option B) |

### 2.6 Provenance checklist (what “all sources covered” means)

| Input | Has named URL / file? | Obtainable in this env? | In `processed_real` as real? |
|---|---|---|---|
| `pcrit` / `pflex` | Yes — OpenEI Miramar | Yes (browser/fetch path) | Yes |
| Optional CAISO `SDGE` shape | Yes — EMS 2023 xlsx | Yes (curl verified) | Optional / not yet wired |
| `pv` | Yes — PVWatts UI/API + CAISO/OEDI fallbacks | **UI/API no** here; CAISO/OEDI TBD | **No** (proxy) |
| `rho_*` | Yes — synthetic A; PSPS/NWS for B | A yes; B not built | Synthetic |
| `c_buy` | Yes — SDG&E TOU-DR1 in code + sdge.com | Yes | N/A (constants) |
| `g_t` | Derived from ρ | Yes | Derived |

---

## 3. Target data products

```
data/raw/
  openei_residential.csv              # OpenEI Miramar BASE (or other SD station)
  pvwatts_sandiego.csv                # PVWatts hourly OR scaled CA solar
  caiso/historical_ems_hourly_load_2023.xlsx   # optional SDGE MW shape
  # optional: psps_events.csv / fire_weather.csv for ρ Option B

data/processed_real/
  pv.npy
  pcrit.npy
  pflex.npy
  rho_normal.npy
  rho_highrisk.npy
```

Config:

```yaml
# configs/real_data.yaml
data_dir: data/processed_real
```

---

## 4. Recommended real-data composition (v1 → v1.1)

**v1 (honest hybrid, trainable now)**  
- Load: OpenEI Miramar → `pcrit`/`pflex`  
- PV: proxy **or** user-supplied PVWatts CSV from a machine that can reach NREL  
- ρ: synthetic A  
- Prices: SDG&E TOU constants  

**v1.1 (maximize California real)**  
- Load: keep OpenEI split; optionally reshape magnitude with CAISO `SDGE`  
- PV: scaled CAISO solar or OEDI San Diego county DPV (bypass NREL DNS)  
- ρ: still A, or B from PSPS event calendar  
- Prices: unchanged TOU  

---

## 5. Implementation tasks

### Task 1 — Document download steps + filenames
**Files:** this plan, `README.md`  
- Exact OpenEI Miramar URL (flat BASE CSV)  
- PVWatts UI steps when API blocked; CAISO/OEDI PV fallback  
- CAISO EMS xlsx URL + `SDGE` column  
- Expected columns; fail loudly if missing  

### Task 2 — CLI: `scripts/build_real_processed.py`
```bash
PYTHONPATH=src python scripts/build_real_processed.py \
  --pv data/raw/pvwatts_sandiego.csv \
  --load data/raw/openei_residential.csv \
  --out data/processed_real
```
- Assert length **8760**  
- Write five `.npy` via `save_processed`  
- Print peak/mean stats  

### Task 2b — (optional) CAISO + OpenEI mix
- Script/flag: scale CAISO `SDGE` to residential ceiling; apply OpenEI hourly crit/flex fractions  

### Task 3 — Config overlay `configs/real_data.yaml`
- `data_dir: data/processed_real`  
- Do **not** break pytest synthetic fixtures  

### Task 4 — Eval start hours
ρ mode A: keep current high-ρ starts.  
ρ mode B: recompute held-out starts; document them.

### Task 5 — Retrain + re-eval
1. Build `data/processed_real` with best available real PV  
2. Train PPO mix (+ shield) via `tide/launch_ppo_mix_real_*.sh`  
3. SAC when ready; new `results_*_real/` roots  

### Task 6 — Paper / partner honesty
State per series: measured vs scaled system vs synthetic (especially ρ and any proxy PV).

---

## 6. Acceptance checklist

- [x] OpenEI Miramar CSV in `data/raw/` with provenance URL  
- [x] CAISO EMS 2023 xlsx obtainable; `SDGE` column documented  
- [ ] Real PV CSV (PVWatts or CAISO/OEDI scaled) replaces proxy  
- [x] `build_real_processed.py` writes 8760 arrays under `data/processed_real/` (load real; PV pending)  
- [ ] Source matrix in this plan matches README “Generate data”  
- [ ] `pytest` still offline-green  
- [ ] Smoke env episode on `data_dir=data/processed_real`  
- [ ] PPO/SAC retrained on real composition; ρ provenance stated  

---

## 7. Suggested order of work

1. Keep OpenEI Miramar load (done)  
2. Unblock **real PV**: user UI download **or** wire CAISO/OEDI solar scaler  
3. Rebuild `processed_real`; smoke env  
4. Retrain PPO Seed 0 gate → full seed fan-out  
5. Optional: CAISO `SDGE` reshape + ρ Option B  

---

## 8. CityLearn Option B (official Challenge 2023 + SDG&E TOU)

Parallel path using `CityLearnEnv` (not `SDGEMicrogridPSPS-v0` `data_dir`).

Official stack ([CityLearn refs](https://www.citylearn.net/references.html)):

| Piece | Source |
|---|---|
| Simulator | **`CityLearn==2.1b12`** |
| Dataset | **The CityLearn Challenge 2023** — DOI https://doi.org/10.18738/T8/SXFWTI (`citylearn_challenge_2023_phase_*`) |
| Prices | Overwrite `pricing.csv` with **SDG&E TOU-DR1** |
| Outages / PSPS | **Keep** Challenge 2023 `ReliabilityMetricsPowerOutage` (phase_3_* variants differ by outage `random_seed`) |
| Weather / carbon | Bundled with Challenge 2023 |

**Prepare:**
```bash
pip install 'CityLearn==2.1b12'   # prefer Python 3.10 venv; see scripts/run_citylearn2023.sh
PYTHONPATH=src python scripts/prepare_citylearn_2023_sdge.py --smoke
# → data/raw/citylearn_challenge_2023_sdge/schema.json
# config: configs/citylearn_2023_sdge.yaml
```

**Code:** `scripts/prepare_citylearn_2023_sdge.py`, `src/sdge_microgrid/citylearn_bridge.py`, `configs/citylearn_2023_sdge.yaml`.

**Honesty note:** Challenge 2023 sites ≠ San Diego feeder AMI; outages are **reliability-metric stochastic**, not SDG&E PSPS calendars. Pin `2.1b12` for challenge-comparable dynamics (later CityLearn may differ).

---

## 9. Out of scope (this plan)

- Changing battery hardware constants  
- Removing synthetic generator (still required for CI)  
- Claiming PSPS hazard is “real” while using Option A ρ  
- Treating CAISO system MW as literal home kW without scaling/split documentation  
- Drop-in replacing SB3 `SDGEMicrogridPSPS-v0` training with CityLearn without a new train script  
