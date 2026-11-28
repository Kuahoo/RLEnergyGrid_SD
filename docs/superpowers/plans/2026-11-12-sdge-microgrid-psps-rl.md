# SDGE Microgrid PSPS RL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development with superpowers:dispatching-parallel-agents. Prefer **multi-agent parallel lanes** below over single-threaded task order whenever interfaces are stable. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `SDGEMicrogridPSPS-v0` (Gymnasium + Stable-Baselines3) for risk-aware solar-plus-storage dispatch under SDG&E TOU-DR1 tariffs and stochastic PSPS outages, then train/compare PPO and SAC against economic and conservative baselines on survival, cost, and curtailment metrics — **training and multi-seed sweeps on CSU TIDE NVIDIA L40 GPUs**.

**Architecture:** Hourly traces (PV, critical/flexible load, ρ warning) feed a custom Gymnasium MDP with battery physics, TOU tariffs, and a ρ-driven two-state grid Markov chain. Rule baselines and SB3 PPO/SAC share the same env API. Training runs as **one containerized TIDE job per (algo, seed)** with `device=cuda` on an L40 (default TIDE GPU; avoid scarce A100 unless justified). A multi-seed eval harness freezes policies, runs held-out normal vs high-risk weeks, and emits learning curves, a 72-hour trajectory plot, and a comparative metric table. Implementation is split across **parallel coding agents** (Lane A–E) that merge at interface gates.

**Tech Stack:** Python 3.11 (TIDE `pytorch-notebook` image), Gymnasium, NumPy, Pandas, **PyTorch CUDA**, Stable-Baselines3, Matplotlib, PyYAML, pytest. Compute: CSU TIDE — prefer **L40 48 GB** GPU nodes (17 nodes × 4 GPUs); default interactive shape **8 CPU / 32 GB RAM / 1× L40**. Reference: `docs/context/TIDE.md`.

**Spec:** `ae696_energy.pdf` / `docs/superpowers/specs/2026-11-12-sdge-microgrid-psps-design.md`  
**Cluster context:** `docs/context/TIDE.md`

## Global Constraints

- Env id: `SDGEMicrogridPSPS-v0`
- Δt = 1.0 h; E_nom = 27.0 kWh; P_max = 10.0 kW; η = 0.95
- SoC ∈ [0.1, 0.95]; SoC₀ ~ U(0.3, 0.8); episode T = 168; γ = 0.99
- Action Box: low=`[-1.0, 0.0]`, high=`[1.0, 1.0]`
- Observation Box shape `(9,)` float32; order `[SoC, Pcrit, Pflex, Ppv, cbuy, g, rho, sin_h, cos_h]`
- c_buy on-peak (h ∈ {16,17,18,19,20}) = 0.691; else super off-peak = 0.374; c_sell = 0.05
- c_deg = 0.02; w_flex = 1.50; w_crit = 25.00 (all $/kWh)
- P_batt > 0 discharges; P_batt < 0 charges; SoC update: `SoC - (P_batt * dt / E_nom) * eta**sign(P_batt)` with `sign(0)=0` → η⁰ = 1
- When g=0: clamp grid import/export to 0; L_crit uses P_avail = P_pv + max(P_batt, 0)
- Conservative baseline reserve threshold: ρ ≥ 0.25
- Train: 1e6 steps × 5 seeds for PPO and SAC; eval: 20 episodes/seed (10 normal, 10 high-risk)
- Package root: `src/sdge_microgrid/`; tests under `tests/`; no network calls inside unit tests (use fixtures)
- **TIDE GPU (required for full training):** `device: cuda` in config; SB3 `policy_kwargs` / model `device="cuda"`; pin each job with `CUDA_VISIBLE_DEVICES` (one L40 per job). Do **not** default to A100 (`GPU-Advanced`); L40 is the default system GPU per `docs/context/TIDE.md`.
- **TIDE runtime image:** Jupyter Stack **PyTorch Notebook** (`pytorch-notebook`) on CSU TIDE / SDSU JupyterHub for interactive work; longer multi-seed sweeps as **TIDE batch container jobs** (parallelize across seeds).
- **Local/CI:** unit tests may run CPU-only; training smoke tests skip CUDA if `torch.cuda.is_available()` is false.
- **Multi-agent:** never edit another lane’s owned files in the same commit without coordinator merge; respect lane file ownership table below.

## Multi-Agent Execution Model

Use **five parallel agent lanes**. A **Coordinator** agent (this session or a lead subagent) only merges at gates, resolves interface conflicts, and launches TIDE jobs. Implementer subagents must not inherit unrelated lane context — pass only their task slice + Global Constraints + owned file list.

| Lane | Role (human map) | Owns | Tasks | Parallel with |
|------|------------------|------|-------|---------------|
| **A — Env Core** | Kaho | `constants`, `tariffs`, `physics`, `data/*`, `env/*`, `baselines/*`, `scripts/generate_synthetic_data.py` | 1 (shared start), 2, 3, 6, 7, 8 | B after Task 1; 2∥3∥6 |
| **B — Risk** | Deepanshu | `reward.py`, `outage.py`, reward tests, `scripts/reward_sensitivity.py` | 4, 5, 16 | A after Task 1; 4 needs Task 2; 5 ∥ 2/3/6 |
| **C — PPO Train** | Kaho | `scripts/train_ppo.py`, `tide/launch_ppo_*.sh`, `results/ppo/` | 12 (after shared Task 11) | D after Task 11 |
| **D — SAC Train** | Deepanshu | `scripts/train_sac.py`, `tide/launch_sac_*.sh`, `results/sac/` | 13 (after shared Task 11) | C after Task 11 |
| **E — Eval/Plots** | Deepanshu (+ Kaho review) | `eval/*`, `scripts/evaluate_all.py`, `scripts/plot_results.py`, `scripts/check_hypotheses.py` | 9, 10, 14, 15, 17 | After env (7) for 9–10; after C∥D models for 14/15/17 |

**Dependency gates (Coordinator enforces):**

```
Task1 ──┬── LaneA: 2,3,6 ──┐
        ├── LaneB: 5 ──────┼── Task7 (A) ── Task8 (A) ── Task9–10 (E)
        └── LaneB: 4 (after 2) ─┘
                                    │
                              Task11 TIDE device (shared, one agent)
                                    │
                         ┌──────────┴──────────┐
                         C: Task12 PPO×5 GPU   D: Task13 SAC×5 GPU
                         └──────────┬──────────┘
                              Task14–17 eval/plots/sensitivity/docs
```

**TIDE job fan-out (after Task 11–13 scripts exist):** submit **10 batch jobs** = `{ppo,sac} × seeds {0..4}`, each with 1× L40, 8 CPU, 32 GB RAM. Coordinator tracks job IDs; Lane E starts only when all `results/{ppo,sac}/seed_*/best_model.zip` exist (or document partial eval).

**Subagent dispatch rules:**
1. After Task 1 merges, dispatch Lane A and Lane B implementers **in parallel** (use dispatching-parallel-agents).
2. After Task 7+8+10 merge, dispatch Task 11 once, then **parallel** Lane C and Lane D.
3. Fresh implementer per task; task-reviewer after each; Coordinator does not re-implement.

---

## File Structure

```
pyproject.toml
requirements.txt
README.md
docs/context/TIDE.md
configs/default.yaml
configs/tide_l40.yaml
src/sdge_microgrid/
  __init__.py
  constants.py
  device.py          # CUDA/TIDE device selection
  tariffs.py
  physics.py
  reward.py
  outage.py
  data/
    __init__.py
    synthetic.py
    preprocess.py
    loader.py
  env/
    __init__.py
    microgrid_env.py
    register.py
  baselines/
    __init__.py
    economic.py
    conservative.py
  eval/
    __init__.py
    metrics.py
    runner.py
    plots.py
    sensitivity.py
    sb3_policy.py
scripts/
  generate_synthetic_data.py
  train_ppo.py
  train_sac.py
  evaluate_all.py
  plot_results.py
  reward_sensitivity.py
  check_hypotheses.py
tide/
  README.md                 # how to start pytorch-notebook + batch jobs
  check_gpu.py
  launch_ppo_seed.sh
  launch_sac_seed.sh
  launch_all_seeds.sh       # fans out 10 jobs (PPO+SAC × 5)
  jupyter_bootstrap.sh      # pip install -e . inside TIDE notebook
tests/
  test_tariffs.py
  test_physics.py
  test_reward.py
  test_outage.py
  test_data_loader.py
  test_env.py
  test_baselines.py
  test_metrics.py
  test_device.py
  test_train_smoke.py
  conftest.py
data/
  raw/          # gitignored NREL/OpenEI downloads
  processed/    # committed synthetic fixtures + generated arrays
  fixtures/     # tiny CSVs for CI
results/        # gitignored runs, models, figures (on TIDE Ceph home)
```

---

### Task 1: Project scaffolding and constants

**Agent lane:** Coordinator + Lane A (shared bootstrap; single agent only)  
**Parallel:** none — blocks all lanes

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `src/sdge_microgrid/__init__.py`
- Create: `src/sdge_microgrid/constants.py`
- Create: `configs/default.yaml`
- Create: `configs/tide_l40.yaml`
- Create: `tests/test_constants.py`
- Create: `.gitignore`

**Interfaces:**
- Consumes: nothing
- Produces: module `sdge_microgrid.constants` with all numeric MDP parameters as module-level floats/ints; `configs/default.yaml` + `configs/tide_l40.yaml` mirroring train/eval/TIDE knobs

- [ ] **Step 1: Write the failing test**

```python
# tests/test_constants.py
from sdge_microgrid import constants as C


def test_core_mdp_constants():
    assert C.DT == 1.0
    assert C.E_NOM == 27.0
    assert C.P_MAX == 10.0
    assert C.ETA == 0.95
    assert C.SOC_MIN == 0.1
    assert C.SOC_MAX == 0.95
    assert C.EPISODE_HOURS == 168
    assert C.GAMMA == 0.99
    assert C.C_BUY_ON_PEAK == 0.691
    assert C.C_BUY_SUPER_OFF == 0.374
    assert C.C_SELL == 0.05
    assert C.C_DEG == 0.02
    assert C.W_FLEX == 1.50
    assert C.W_CRIT == 25.00
    assert C.RHO_RESERVE_THRESHOLD == 0.25
    assert C.OBS_DIM == 9
    assert C.ACTION_LOW == (-1.0, 0.0)
    assert C.ACTION_HIGH == (1.0, 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src pytest tests/test_constants.py -v`  
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Write minimal implementation**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "sdge-microgrid"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "gymnasium>=0.29",
  "numpy>=1.26",
  "pandas>=2.1",
  "torch>=2.1",
  "stable-baselines3>=2.3",
  "matplotlib>=3.8",
  "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = ["pytest>=7.4"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

```text
# requirements.txt
gymnasium>=0.29
numpy>=1.26
pandas>=2.1
torch>=2.1
stable-baselines3>=2.3
matplotlib>=3.8
pyyaml>=6.0
pytest>=7.4
```

```python
# src/sdge_microgrid/__init__.py
__version__ = "0.1.0"
```

```python
# src/sdge_microgrid/constants.py
DT = 1.0
E_NOM = 27.0
P_MAX = 10.0
ETA = 0.95
SOC_MIN = 0.1
SOC_MAX = 0.95
SOC0_LOW = 0.3
SOC0_HIGH = 0.8
EPISODE_HOURS = 168
GAMMA = 0.99
C_BUY_ON_PEAK = 0.691
C_BUY_SUPER_OFF = 0.374
C_SELL = 0.05
C_DEG = 0.02
W_FLEX = 1.50
W_CRIT = 25.00
RHO_RESERVE_THRESHOLD = 0.25
ON_PEAK_HOURS = frozenset({16, 17, 18, 19, 20})
OBS_DIM = 9
ACTION_LOW = (-1.0, 0.0)
ACTION_HIGH = (1.0, 1.0)
P_CRIT_MAX = 4.0
P_FLEX_MAX = 8.0
P_PV_MAX = 8.0
TRAIN_TIMESTEPS = 1_000_000
N_SEEDS = 5
EVAL_EPISODES_PER_SEED = 20
EVAL_NORMAL_EPISODES = 10
EVAL_HIGHRISK_EPISODES = 10
ENV_ID = "SDGEMicrogridPSPS-v0"
```

```yaml
# configs/default.yaml
env_id: SDGEMicrogridPSPS-v0
gamma: 0.99
train_timesteps: 1000000
n_seeds: 5
eval_episodes_per_seed: 20
eval_normal: 10
eval_highrisk: 10
w_flex: 1.50
w_crit: 25.00
rho_reserve_threshold: 0.25
data_dir: data/processed
results_dir: results
device: cuda
tide:
  image: pytorch-notebook
  gpu_type: L40
  cpus: 8
  mem_gb: 32
  gpus_per_job: 1
  avoid_gpu_advanced_a100: true
ppo:
  learning_rate: 3.0e-4
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
sac:
  learning_rate: 3.0e-4
  buffer_size: 100000
  batch_size: 256
  learning_starts: 1000
```

```yaml
# configs/tide_l40.yaml
# Overlay for CSU TIDE L40 batch/JupyterHub jobs (see docs/context/TIDE.md)
device: cuda
tide:
  image: pytorch-notebook
  gpu_type: L40
  cpus: 8
  mem_gb: 32
  gpus_per_job: 1
  notes: >
    Default TIDE interactive shape is 8-core CPU, 32 GB RAM, 1x L40.
    Higher-end A100 (GPU-Advanced) is less available — do not request unless needed.
```

```gitignore
# .gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.env
data/raw/
results/
*.zip
.pytest_cache/
.mypy_cache/
*.egg-info/
dist/
build/
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pip install -e ".[dev]" && pytest tests/test_constants.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml requirements.txt src/sdge_microgrid/__init__.py \
  src/sdge_microgrid/constants.py configs/default.yaml configs/tide_l40.yaml \
  tests/test_constants.py .gitignore
git commit -m "chore: scaffold package, MDP constants, and TIDE L40 config"
```

---

### Task 2: TOU-DR1 tariff helper

**Agent lane:** A — Env Core  
**Parallel:** with Tasks 3, 5, 6 after Task 1

**Files:**
- Create: `src/sdge_microgrid/tariffs.py`
- Create: `tests/test_tariffs.py`

**Interfaces:**
- Consumes: `constants.C_BUY_ON_PEAK`, `C_BUY_SUPER_OFF`, `ON_PEAK_HOURS`
- Produces: `buy_price(hour: int) -> float`; `grid_cost(p_net: float, c_buy: float, dt: float = DT) -> float`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tariffs.py
from sdge_microgrid.tariffs import buy_price, grid_cost


def test_buy_price_on_peak_and_off_peak():
    assert buy_price(16) == 0.691
    assert buy_price(20) == 0.691
    assert buy_price(15) == 0.374
    assert buy_price(21) == 0.374
    assert buy_price(3) == 0.374


def test_grid_cost_import_and_export():
    # import 2 kW for 1 h at on-peak
    assert abs(grid_cost(2.0, 0.691) - 1.382) < 1e-9
    # export 2 kW → credit at c_sell
    assert abs(grid_cost(-2.0, 0.691) - (-0.10)) < 1e-9
    assert grid_cost(0.0, 0.691) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tariffs.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'sdge_microgrid.tariffs'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/tariffs.py
from __future__ import annotations

from sdge_microgrid.constants import (
    C_BUY_ON_PEAK,
    C_BUY_SUPER_OFF,
    C_SELL,
    DT,
    ON_PEAK_HOURS,
)


def buy_price(hour: int) -> float:
    h = int(hour) % 24
    return C_BUY_ON_PEAK if h in ON_PEAK_HOURS else C_BUY_SUPER_OFF


def grid_cost(p_net: float, c_buy: float, dt: float = DT) -> float:
    """C_grid = c_buy * max(P_net,0)*dt - c_sell * max(-P_net,0)*dt."""
    return c_buy * max(p_net, 0.0) * dt - C_SELL * max(-p_net, 0.0) * dt
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tariffs.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/tariffs.py tests/test_tariffs.py
git commit -m "feat: add SDG&E TOU-DR1 buy price and grid cost helpers"
```

---

### Task 3: Battery physics and SoC clipping

**Agent lane:** A — Env Core  
**Parallel:** with Tasks 2, 5, 6 after Task 1

**Files:**
- Create: `src/sdge_microgrid/physics.py`
- Create: `tests/test_physics.py`

**Interfaces:**
- Consumes: constants `E_NOM`, `ETA`, `SOC_MIN`, `SOC_MAX`, `P_MAX`, `DT`
- Produces:
  - `clip_battery_power(soc: float, p_batt_cmd: float) -> float`
  - `next_soc(soc: float, p_batt: float) -> float`
  - `eta_factor(p_batt: float) -> float` where `eta ** sign(p_batt)` and `sign(0)=0`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_physics.py
import numpy as np
from sdge_microgrid.physics import clip_battery_power, next_soc, eta_factor


def test_eta_factor_sign_convention():
    assert eta_factor(5.0) == 0.95
    assert abs(eta_factor(-5.0) - (1.0 / 0.95)) < 1e-12
    assert eta_factor(0.0) == 1.0


def test_next_soc_discharge_and_charge():
    # discharge 10 kW for 1 h from SoC=0.8
    soc1 = next_soc(0.8, 10.0)
    expected = 0.8 - (10.0 * 1.0 / 27.0) * 0.95
    assert abs(soc1 - expected) < 1e-9
    # charge -10 kW
    soc2 = next_soc(0.5, -10.0)
    expected2 = 0.5 - (-10.0 * 1.0 / 27.0) * (1.0 / 0.95)
    assert abs(soc2 - expected2) < 1e-9


def test_clip_respects_soc_bounds():
    # near empty: cannot discharge fully
    p = clip_battery_power(0.11, 10.0)
    assert next_soc(0.11, p) >= 0.1 - 1e-9
    # near full: cannot charge fully
    p2 = clip_battery_power(0.94, -10.0)
    assert next_soc(0.94, p2) <= 0.95 + 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_physics.py -v`  
Expected: FAIL with import error for `physics`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/physics.py
from __future__ import annotations

import math

from sdge_microgrid.constants import DT, E_NOM, ETA, P_MAX, SOC_MAX, SOC_MIN


def eta_factor(p_batt: float) -> float:
    if p_batt > 0.0:
        return ETA
    if p_batt < 0.0:
        return 1.0 / ETA
    return 1.0


def next_soc(soc: float, p_batt: float, dt: float = DT) -> float:
    return soc - (p_batt * dt / E_NOM) * eta_factor(p_batt)


def clip_battery_power(soc: float, p_batt_cmd: float, dt: float = DT) -> float:
    """Clip commanded P_batt so next SoC stays in [SOC_MIN, SOC_MAX] and |P|<=P_MAX."""
    p = float(max(-P_MAX, min(P_MAX, p_batt_cmd)))
    # discharge limit: soc - (p*dt/E)*eta >= SOC_MIN  => p <= (soc-SOC_MIN)*E/(dt*eta)
    if p > 0.0:
        max_dis = (soc - SOC_MIN) * E_NOM / (dt * ETA)
        p = min(p, max(0.0, max_dis))
    elif p < 0.0:
        # charge: soc - (p*dt/E)*(1/eta) <= SOC_MAX
        # p negative: max |charge| = (SOC_MAX-soc)*E*eta/dt
        max_ch = (SOC_MAX - soc) * E_NOM * ETA / dt
        p = max(p, -max(0.0, max_ch))
    # numerical guard
    soc_next = next_soc(soc, p, dt)
    if soc_next < SOC_MIN:
        p = 0.0 if p > 0 else p
    if soc_next > SOC_MAX:
        p = 0.0 if p < 0 else p
    return float(p)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_physics.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/physics.py tests/test_physics.py
git commit -m "feat: implement battery SoC dynamics and power clipping"
```

---

### Task 4: Risk-aware reward

**Agent lane:** B — Risk  
**Parallel:** with Tasks 3, 5, 6 once Task 2 (`tariffs.grid_cost`) is merged

**Files:**
- Create: `src/sdge_microgrid/reward.py`
- Create: `tests/test_reward.py`

**Interfaces:**
- Consumes: `tariffs.grid_cost`; constants `C_DEG`, `W_FLEX`, `W_CRIT`, `DT`
- Produces: `dataclass StepEconomics` and `compute_reward(...)` returning `(reward: float, info: dict)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_reward.py
from sdge_microgrid.reward import compute_reward


def test_grid_tied_import_cost_only():
    # g=1, no shed, no unmet crit; P_served=3, Ppv=1, Pbatt=0 => Pnet=2
    r, info = compute_reward(
        g=1.0,
        p_crit=2.0,
        p_flex=1.0,
        u_shed=0.0,
        p_pv=1.0,
        p_batt=0.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
    )
    # Cgrid = 0.691*2 = 1.382; cdeg=0; flex=0; Lcrit=0
    assert abs(r - (-1.382)) < 1e-9
    assert info["l_crit"] == 0.0
    assert abs(info["c_grid"] - 1.382) < 1e-9


def test_islanded_unmet_critical_penalty():
    # g=0, Ppv=0, Pbatt=0, Pcrit=2 => Lcrit=2, reward = -25*2
    r, info = compute_reward(
        g=0.0,
        p_crit=2.0,
        p_flex=1.0,
        u_shed=0.0,
        p_pv=0.0,
        p_batt=0.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
    )
    assert abs(info["l_crit"] - 2.0) < 1e-9
    # c_grid forced 0 when islanded; flex penalty 1.5*0*1=0; deg=0
    assert abs(r - (-50.0)) < 1e-9


def test_flex_shed_penalty_and_degradation():
    r, info = compute_reward(
        g=1.0,
        p_crit=1.0,
        p_flex=2.0,
        u_shed=0.5,
        p_pv=0.0,
        p_batt=4.0,
        c_buy=0.374,
        w_flex=1.5,
        w_crit=25.0,
    )
    # P_served = 1 + 0.5*2 = 2; Pnet = 2 - 0 - 4 = -2; Cgrid = -0.05*2 = -0.1
    # cdeg = 0.02*4; wflex = 1.5*(0.5*2)=1.5; Lcrit=0
    # R = -((-0.1) + 0.08 + 1.5 + 0) = -1.48
    assert abs(info["c_deg"] - 0.08) < 1e-9
    assert abs(info["c_flex"] - 1.5) < 1e-9
    assert abs(r - (-1.48)) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_reward.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/reward.py
from __future__ import annotations

from sdge_microgrid.constants import C_DEG, DT, W_CRIT, W_FLEX
from sdge_microgrid.tariffs import grid_cost


def compute_reward(
    *,
    g: float,
    p_crit: float,
    p_flex: float,
    u_shed: float,
    p_pv: float,
    p_batt: float,
    c_buy: float,
    w_flex: float = W_FLEX,
    w_crit: float = W_CRIT,
    dt: float = DT,
) -> tuple[float, dict]:
    u_shed = float(min(1.0, max(0.0, u_shed)))
    p_served = p_crit + (1.0 - u_shed) * p_flex
    p_net = p_served - p_pv - p_batt

    if g >= 0.5:
        c_grid = grid_cost(p_net, c_buy, dt)
        l_crit = 0.0
    else:
        c_grid = 0.0
        p_avail = p_pv + max(p_batt, 0.0)
        l_crit = max(p_crit - p_avail, 0.0) * dt

    c_deg = C_DEG * abs(p_batt) * dt
    c_flex = w_flex * (u_shed * p_flex * dt)
    c_crit = w_crit * l_crit
    # Proposal: R = -(g * Cgrid + cdeg + wflex*... + wcrit*Lcrit). When g=0, g*Cgrid=0.
    reward = -(float(g) * c_grid + c_deg + c_flex + c_crit)
    info = {
        "p_served": p_served,
        "p_net": p_net,
        "c_grid": c_grid,
        "c_deg": c_deg,
        "c_flex": c_flex,
        "l_crit": l_crit,
        "c_crit": c_crit,
    }
    return float(reward), info
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_reward.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/reward.py tests/test_reward.py
git commit -m "feat: implement risk-aware microgrid reward with critical penalty"
```

---

### Task 5: Stochastic PSPS Markov outage model

**Agent lane:** B — Risk  
**Parallel:** with Tasks 2, 3, 6 after Task 1 (no dependency on tariffs)

**Files:**
- Create: `src/sdge_microgrid/outage.py`
- Create: `tests/test_outage.py`

**Interfaces:**
- Consumes: NumPy Generator
- Produces: `class PSPSMarkovChain` with `reset(g0: int=1) -> int`, `step(rho: float) -> int`, and factory `make_default_chain(rng)`

**Design (calibrated to 24–48 h PSPS):**
- States: g ∈ {0,1}
- `P(1→0) = clip(0.02 + 0.40 * rho, 0, 1)`  (rare when ρ≈0; ~42%/h when ρ=1)
- `P(0→1) = 1/36`  (mean ~36 h islanded ≈ mid of 24–48 h)
- Persist `g` until transition draws fire

- [ ] **Step 1: Write the failing test**

```python
# tests/test_outage.py
import numpy as np
from sdge_microgrid.outage import PSPSMarkovChain


def test_low_rho_rarely_outages():
    rng = np.random.default_rng(0)
    chain = PSPSMarkovChain(rng)
    g = chain.reset(1)
    outages = 0
    for _ in range(10_000):
        g = chain.step(rho=0.0)
        outages += int(g == 0)
    assert outages < 500  # <5% hours


def test_high_rho_can_enter_outage():
    rng = np.random.default_rng(1)
    chain = PSPSMarkovChain(rng)
    chain.reset(1)
    saw = False
    for _ in range(500):
        if chain.step(rho=1.0) == 0:
            saw = True
            break
    assert saw


def test_mean_island_duration_near_36h():
    rng = np.random.default_rng(2)
    chain = PSPSMarkovChain(rng, p_restore=1.0 / 36.0)
    durations = []
    for _ in range(200):
        chain.reset(0)
        d = 1
        while chain.step(rho=0.0) == 0 and d < 500:
            d += 1
        durations.append(d)
    assert 25.0 < float(np.mean(durations)) < 50.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_outage.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/outage.py
from __future__ import annotations

import numpy as np


class PSPSMarkovChain:
    def __init__(
        self,
        rng: np.random.Generator,
        *,
        p_outage_base: float = 0.02,
        p_outage_rho_scale: float = 0.40,
        p_restore: float = 1.0 / 36.0,
    ) -> None:
        self.rng = rng
        self.p_outage_base = p_outage_base
        self.p_outage_rho_scale = p_outage_rho_scale
        self.p_restore = p_restore
        self.g = 1

    def reset(self, g0: int = 1) -> int:
        self.g = int(g0)
        return self.g

    def step(self, rho: float) -> int:
        rho = float(np.clip(rho, 0.0, 1.0))
        u = self.rng.random()
        if self.g == 1:
            p01 = float(np.clip(self.p_outage_base + self.p_outage_rho_scale * rho, 0.0, 1.0))
            if u < p01:
                self.g = 0
        else:
            if u < self.p_restore:
                self.g = 1
        return self.g
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_outage.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/outage.py tests/test_outage.py
git commit -m "feat: add rho-driven two-state PSPS Markov outage model"
```

---

### Task 6: Synthetic / processed data pipeline

**Agent lane:** A — Env Core  
**Parallel:** with Tasks 2, 3, 5 after Task 1

**Files:**
- Create: `src/sdge_microgrid/data/__init__.py`
- Create: `src/sdge_microgrid/data/synthetic.py`
- Create: `src/sdge_microgrid/data/preprocess.py`
- Create: `src/sdge_microgrid/data/loader.py`
- Create: `scripts/generate_synthetic_data.py`
- Create: `tests/test_data_loader.py`
- Create: `tests/conftest.py`
- Create: `data/fixtures/` (via script)

**Interfaces:**
- Consumes: constants max powers
- Produces:
  - `generate_year_traces(seed: int) -> dict[str, np.ndarray]` keys `pv, pcrit, pflex, rho_normal, rho_highrisk` each shape `(8760,)`
  - `save_processed(dir, traces)`, `load_week(dir, start_hour, scenario) -> WeekTrace`
  - `WeekTrace`: dataclass with arrays length 168 for pv/pcrit/pflex/rho and `hours`

**OpenEI/NREL note:** Real CSV download is optional offline work (document URLs in README). Unit tests and CI use synthetic traces that respect proposal bounds. `preprocess.py` provides parsers that map OpenEI columns `InteriorLights`, `InteriorEquipment` → Pcrit and `Heating`, `Cooling`, `WaterHeating` → Pflex when real files exist under `data/raw/`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data_loader.py
from pathlib import Path
import numpy as np
from sdge_microgrid.data.synthetic import generate_year_traces, save_processed
from sdge_microgrid.data.loader import load_week


def test_synthetic_bounds_and_week_length(tmp_path: Path):
    traces = generate_year_traces(seed=0)
    assert traces["pv"].shape == (8760,)
    assert traces["pv"].min() >= 0.0
    assert traces["pv"].max() <= 8.0 + 1e-6
    assert traces["pcrit"].max() <= 4.0 + 1e-6
    assert traces["pflex"].max() <= 8.0 + 1e-6
    save_processed(tmp_path, traces)
    week = load_week(tmp_path, start_hour=100, scenario="normal")
    assert len(week.pv) == 168
    assert len(week.rho) == 168
    assert week.rho.max() < 0.2
    week_h = load_week(tmp_path, start_hour=100, scenario="highrisk")
    assert week_h.rho.mean() > week.rho.mean()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_loader.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/data/__init__.py
from sdge_microgrid.data.loader import WeekTrace, load_week
from sdge_microgrid.data.synthetic import generate_year_traces, save_processed

__all__ = ["WeekTrace", "load_week", "generate_year_traces", "save_processed"]
```

```python
# src/sdge_microgrid/data/synthetic.py
from __future__ import annotations

from pathlib import Path

import numpy as np


def generate_year_traces(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    hours = np.arange(8760)
    hod = hours % 24
    # Simple solar shape scaled to [0, 8] kW
    solar = np.clip(np.sin((hod - 6) / 24 * 2 * np.pi) * 8.0, 0.0, 8.0)
    solar = solar * (0.7 + 0.3 * rng.random(8760))
    pcrit = np.clip(1.0 + 0.8 * np.sin((hod - 18) / 24 * 2 * np.pi) + 0.3 * rng.random(8760), 0.0, 4.0)
    pflex = np.clip(2.0 + 2.5 * (hod >= 17) * (hod <= 22) + rng.random(8760), 0.0, 8.0)
    # Normal: low rho; highrisk: Santa Ana bursts
    rho_normal = rng.uniform(0.0, 0.05, size=8760)
    rho_highrisk = rho_normal.copy()
    for start in (2000, 4500, 7000):
        rho_highrisk[start : start + 72] = rng.uniform(0.4, 0.95, size=72)
    return {
        "pv": solar.astype(np.float64),
        "pcrit": pcrit.astype(np.float64),
        "pflex": pflex.astype(np.float64),
        "rho_normal": rho_normal.astype(np.float64),
        "rho_highrisk": rho_highrisk.astype(np.float64),
    }


def save_processed(directory: Path | str, traces: dict[str, np.ndarray]) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for k, v in traces.items():
        np.save(d / f"{k}.npy", v)
```

```python
# src/sdge_microgrid/data/loader.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sdge_microgrid.constants import EPISODE_HOURS


@dataclass(frozen=True)
class WeekTrace:
    pv: np.ndarray
    pcrit: np.ndarray
    pflex: np.ndarray
    rho: np.ndarray
    start_hour: int

    def __post_init__(self) -> None:
        n = EPISODE_HOURS
        assert self.pv.shape == (n,)
        assert self.pcrit.shape == (n,)
        assert self.pflex.shape == (n,)
        assert self.rho.shape == (n,)


def load_week(
    directory: Path | str,
    start_hour: int,
    scenario: str = "normal",
) -> WeekTrace:
    d = Path(directory)
    n = EPISODE_HOURS
    sl = slice(start_hour, start_hour + n)
    pv = np.load(d / "pv.npy")[sl]
    pcrit = np.load(d / "pcrit.npy")[sl]
    pflex = np.load(d / "pflex.npy")[sl]
    key = "rho_highrisk" if scenario == "highrisk" else "rho_normal"
    rho = np.load(d / f"{key}.npy")[sl]
    return WeekTrace(pv=pv, pcrit=pcrit, pflex=pflex, rho=rho, start_hour=start_hour)
```

```python
# src/sdge_microgrid/data/preprocess.py
"""Optional parsers for NREL PVWatts / OpenEI TMY3 CSVs when present in data/raw/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def preprocess_openei_residential(csv_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    crit_cols = [c for c in df.columns if "Interior" in c or "Lighting" in c]
    flex_cols = [c for c in df.columns if any(k in c for k in ("Heating", "Cooling", "Water"))]
    if not crit_cols or not flex_cols:
        raise ValueError(f"Unexpected OpenEI columns: {list(df.columns)}")
    pcrit = df[crit_cols].sum(axis=1).to_numpy(dtype=np.float64)
    pflex = df[flex_cols].sum(axis=1).to_numpy(dtype=np.float64)
    # Scale into proposal bounds if needed
    if pcrit.max() > 4.0:
        pcrit = pcrit * (4.0 / pcrit.max())
    if pflex.max() > 8.0:
        pflex = pflex * (8.0 / pflex.max())
    return pcrit, pflex


def preprocess_pvwatts(csv_path: Path | str) -> np.ndarray:
    df = pd.read_csv(csv_path)
    col = "AC System Output (W)" if "AC System Output (W)" in df.columns else df.columns[-1]
    pv_kw = df[col].to_numpy(dtype=np.float64) / 1000.0
    if pv_kw.max() > 8.0:
        pv_kw = pv_kw * (8.0 / pv_kw.max())
    return pv_kw
```

```python
# scripts/generate_synthetic_data.py
from pathlib import Path
from sdge_microgrid.data.synthetic import generate_year_traces, save_processed

if __name__ == "__main__":
    out = Path("data/processed")
    traces = generate_year_traces(seed=42)
    save_processed(out, traces)
    print(f"Wrote traces to {out}")
```

```python
# tests/conftest.py
from pathlib import Path
import pytest
from sdge_microgrid.data.synthetic import generate_year_traces, save_processed


@pytest.fixture(scope="session")
def processed_data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("processed")
    save_processed(d, generate_year_traces(seed=123))
    return d
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data_loader.py -v`  
Expected: PASS

Also run: `PYTHONPATH=src python scripts/generate_synthetic_data.py`  
Expected: `data/processed/*.npy` written

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/data/ scripts/generate_synthetic_data.py \
  tests/test_data_loader.py tests/conftest.py data/processed/
git commit -m "feat: add synthetic San Diego traces and week loader"
```

---

### Task 7: Gymnasium environment `SDGEMicrogridPSPS-v0`

**Agent lane:** A — Env Core  
**Parallel:** none — gate requires Tasks 2–6 merged

**Files:**
- Create: `src/sdge_microgrid/env/__init__.py`
- Create: `src/sdge_microgrid/env/microgrid_env.py`
- Create: `src/sdge_microgrid/env/register.py`
- Modify: `src/sdge_microgrid/__init__.py` (import register side-effect)
- Create: `tests/test_env.py`

**Interfaces:**
- Consumes: physics, reward, outage, tariffs, loader, constants
- Produces: `class SDGEMicrogridEnv(gym.Env)` with `reset(seed, options) -> (obs, info)`, `step(action) -> (obs, reward, terminated, truncated, info)`; registration of `SDGEMicrogridPSPS-v0`

**Constructor args:**
```python
SDGEMicrogridEnv(
    data_dir: str | Path,
    *,
    start_hour: int | None = None,
    scenario: str = "normal",  # "normal" | "highrisk"
    w_flex: float = W_FLEX,
    w_crit: float = W_CRIT,
    render_mode: str | None = None,
)
```
`options` on reset may override `start_hour` / `scenario`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_env.py
import numpy as np
import gymnasium as gym
import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID, EPISODE_HOURS, OBS_DIM


def test_env_spaces_and_episode(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="normal")
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert env.action_space.shape == (2,)
    total_r = 0.0
    for _ in range(EPISODE_HOURS):
        action = env.action_space.sample()
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        assert obs.shape == (OBS_DIM,)
        assert 0.1 - 1e-6 <= obs[0] <= 0.95 + 1e-6
        if trunc or term:
            break
    assert trunc is True
    assert info["t"] == EPISODE_HOURS
    env.close()


def test_island_forces_zero_grid_cost(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="highrisk")
    obs, _ = env.reset(seed=1)
    # Force islanded state via public attributes used by step()
    env.unwrapped.g = 0
    obs, r, term, trunc, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert info["c_grid"] == 0.0
    assert info["p_batt"] >= 0.0  # no grid charging while islanded
    env.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_env.py -v`  
Expected: FAIL with import/registration error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/env/__init__.py
from sdge_microgrid.env.microgrid_env import SDGEMicrogridEnv

__all__ = ["SDGEMicrogridEnv"]
```

```python
# src/sdge_microgrid/env/microgrid_env.py
from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sdge_microgrid.constants import (
    ACTION_HIGH,
    ACTION_LOW,
    DT,
    EPISODE_HOURS,
    OBS_DIM,
    P_MAX,
    SOC0_HIGH,
    SOC0_LOW,
    SOC_MAX,
    SOC_MIN,
    W_CRIT,
    W_FLEX,
)
from sdge_microgrid.data.loader import WeekTrace, load_week
from sdge_microgrid.outage import PSPSMarkovChain
from sdge_microgrid.physics import clip_battery_power
from sdge_microgrid.reward import compute_reward
from sdge_microgrid.tariffs import buy_price


class SDGEMicrogridEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        data_dir: str | Path,
        *,
        start_hour: int | None = None,
        scenario: str = "normal",
        w_flex: float = W_FLEX,
        w_crit: float = W_CRIT,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.default_start_hour = start_hour
        self.default_scenario = scenario
        self.w_flex = w_flex
        self.w_crit = w_crit
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=np.array([SOC_MIN, 0.0, 0.0, 0.0, 0.374, 0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([SOC_MAX, 4.0, 8.0, 8.0, 0.691, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array(ACTION_LOW, dtype=np.float32),
            high=np.array(ACTION_HIGH, dtype=np.float32),
            dtype=np.float32,
        )

        self._week: WeekTrace | None = None
        self._chain: PSPSMarkovChain | None = None
        self.soc = 0.5
        self.t = 0
        self.g = 1
        self._np_random: np.random.Generator | None = None

    def _hour_of_day(self) -> int:
        assert self._week is not None
        return int((self._week.start_hour + self.t) % 24)

    def _obs(self) -> np.ndarray:
        assert self._week is not None
        h = self._hour_of_day()
        ang = 2.0 * np.pi * h / 24.0
        return np.array(
            [
                self.soc,
                float(self._week.pcrit[self.t]),
                float(self._week.pflex[self.t]),
                float(self._week.pv[self.t]),
                buy_price(h),
                float(self.g),
                float(self._week.rho[self.t]),
                np.sin(ang),
                np.cos(ang),
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        opts = options or {}
        scenario = opts.get("scenario", self.default_scenario)
        start = opts.get("start_hour", self.default_start_hour)
        if start is None:
            # leave room for a full week within 8760
            start = int(self.np_random.integers(0, 8760 - EPISODE_HOURS))
        self._week = load_week(self.data_dir, int(start), scenario=str(scenario))
        self._chain = PSPSMarkovChain(self.np_random)
        self.g = self._chain.reset(1)
        self.soc = float(self.np_random.uniform(SOC0_LOW, SOC0_HIGH))
        self.t = 0
        return self._obs(), {"t": 0, "g": float(self.g)}

    def step(self, action):
        assert self._week is not None and self._chain is not None
        action = np.asarray(action, dtype=np.float64).reshape(2)
        u_batt = float(np.clip(action[0], ACTION_LOW[0], ACTION_HIGH[0]))
        u_shed = float(np.clip(action[1], ACTION_LOW[1], ACTION_HIGH[1]))
        p_batt_cmd = u_batt * P_MAX
        p_batt = clip_battery_power(self.soc, p_batt_cmd, DT)

        p_crit = float(self._week.pcrit[self.t])
        p_flex = float(self._week.pflex[self.t])
        p_pv = float(self._week.pv[self.t])
        c_buy = buy_price(self._hour_of_day())
        rho = float(self._week.rho[self.t])

        # Island: cannot charge from grid — if commanded charge while islanded, zero charge portion
        if self.g == 0 and p_batt < 0.0:
            p_batt = 0.0

        reward, rinfo = compute_reward(
            g=float(self.g),
            p_crit=p_crit,
            p_flex=p_flex,
            u_shed=u_shed,
            p_pv=p_pv,
            p_batt=p_batt,
            c_buy=c_buy,
            w_flex=self.w_flex,
            w_crit=self.w_crit,
        )

        # dynamics
        from sdge_microgrid.physics import next_soc

        self.soc = float(np.clip(next_soc(self.soc, p_batt, DT), SOC_MIN, SOC_MAX))
        self.t += 1
        truncated = self.t >= EPISODE_HOURS
        terminated = False
        if not truncated:
            self.g = self._chain.step(rho)
            obs = self._obs()
        else:
            # terminal obs: repeat last hour features with final soc
            self.t = EPISODE_HOURS - 1
            obs = self._obs()
            self.t = EPISODE_HOURS

        info = {
            "t": self.t,
            "g": float(self.g),
            "rho": rho,
            "p_batt": p_batt,
            "u_shed": u_shed,
            "soc": self.soc,
            "p_crit": p_crit,
            "p_flex": p_flex,
            "p_pv": p_pv,
            **rinfo,
        }
        return obs, float(reward), terminated, truncated, info
```

```python
# src/sdge_microgrid/env/register.py
from gymnasium.envs.registration import register
from sdge_microgrid.constants import ENV_ID

register(
    id=ENV_ID,
    entry_point="sdge_microgrid.env.microgrid_env:SDGEMicrogridEnv",
    max_episode_steps=168,
)
```

```python
# append to src/sdge_microgrid/__init__.py
from sdge_microgrid import env as _env  # noqa: F401
import sdge_microgrid.env.register  # noqa: F401
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_env.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/env/ src/sdge_microgrid/__init__.py tests/test_env.py
git commit -m "feat: register SDGEMicrogridPSPS-v0 Gymnasium environment"
```

---

### Task 8: Rule-based baselines

**Agent lane:** A — Env Core  
**Parallel:** with Task 9 after Task 7 (baselines only need obs layout)

**Files:**
- Create: `src/sdge_microgrid/baselines/__init__.py`
- Create: `src/sdge_microgrid/baselines/economic.py`
- Create: `src/sdge_microgrid/baselines/conservative.py`
- Create: `tests/test_baselines.py`

**Interfaces:**
- Consumes: observation vector layout from constants; `RHO_RESERVE_THRESHOLD`
- Produces:
  - `economic_action(obs: np.ndarray) -> np.ndarray` shape `(2,)` float32
  - `conservative_action(obs: np.ndarray) -> np.ndarray` shape `(2,)` float32

**Policies:**
1. **Economic (risk-blind):** If hour on-peak (`cbuy >= 0.691 - 1e-6`): discharge `u_batt=+1`, `u_shed=0`. Else if `Ppv > Pcrit+Pflex`: charge `u_batt=-1`. Else if hour in {0..5} (super off-peak night): charge `u_batt=-0.5`. Else `u_batt=0`. Always `u_shed=0`. Ignore ρ.
2. **Conservative:** Same as economic unless `ρ >= 0.25`, then `u_batt=0` (100% reserve / halt TOU discharge) and if `g < 0.5` set `u_shed` to keep critical: `u_shed=1.0` when islanded else `0.0`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_baselines.py
import numpy as np
from sdge_microgrid.baselines.economic import economic_action
from sdge_microgrid.baselines.conservative import conservative_action


def _obs(**kw):
    # [SoC, Pcrit, Pflex, Ppv, cbuy, g, rho, sin, cos]
    base = dict(soc=0.7, pcrit=1, pflex=2, ppv=0, cbuy=0.691, g=1, rho=0.0, s=0, c=1)
    base.update(kw)
    return np.array(
        [base["soc"], base["pcrit"], base["pflex"], base["ppv"], base["cbuy"], base["g"], base["rho"], base["s"], base["c"]],
        dtype=np.float32,
    )


def test_economic_discharges_on_peak():
    a = economic_action(_obs(cbuy=0.691))
    assert a[0] == 1.0 and a[1] == 0.0


def test_economic_charges_with_surplus_solar():
    a = economic_action(_obs(cbuy=0.374, ppv=8, pcrit=1, pflex=1))
    assert a[0] == -1.0


def test_conservative_halts_discharge_when_rho_high():
    a = conservative_action(_obs(cbuy=0.691, rho=0.3))
    assert a[0] == 0.0


def test_conservative_sheds_when_islanded():
    a = conservative_action(_obs(g=0.0, rho=0.5, cbuy=0.374))
    assert a[1] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_baselines.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/baselines/__init__.py
from sdge_microgrid.baselines.conservative import conservative_action
from sdge_microgrid.baselines.economic import economic_action

__all__ = ["economic_action", "conservative_action"]
```

```python
# src/sdge_microgrid/baselines/economic.py
from __future__ import annotations

import numpy as np

from sdge_microgrid.constants import C_BUY_ON_PEAK


def _hour_from_obs(sin_h: float, cos_h: float) -> int:
    ang = float(np.arctan2(sin_h, cos_h)) % (2.0 * np.pi)
    return int(round(ang * 24.0 / (2.0 * np.pi))) % 24


def economic_action(obs: np.ndarray) -> np.ndarray:
    soc, pcrit, pflex, ppv, cbuy, g, rho, s, c = [float(x) for x in obs]
    hour = _hour_from_obs(s, c)
    u_batt = 0.0
    if cbuy >= C_BUY_ON_PEAK - 1e-6:
        u_batt = 1.0
    elif ppv > pcrit + pflex:
        u_batt = -1.0
    elif hour <= 5:
        u_batt = -0.5
    return np.array([u_batt, 0.0], dtype=np.float32)
```

```python
# src/sdge_microgrid/baselines/conservative.py
from __future__ import annotations

import numpy as np

from sdge_microgrid.baselines.economic import economic_action
from sdge_microgrid.constants import RHO_RESERVE_THRESHOLD


def conservative_action(obs: np.ndarray) -> np.ndarray:
    rho = float(obs[6])
    g = float(obs[5])
    if rho >= RHO_RESERVE_THRESHOLD:
        u_shed = 1.0 if g < 0.5 else 0.0
        return np.array([0.0, u_shed], dtype=np.float32)
    return economic_action(obs)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_baselines.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/baselines/ tests/test_baselines.py
git commit -m "feat: add economic and conservative rule-based baselines"
```

---

### Task 9: Evaluation metrics

**Agent lane:** E — Eval/Plots  
**Parallel:** with Task 8 after Task 7 info-key contract is known

**Files:**
- Create: `src/sdge_microgrid/eval/__init__.py`
- Create: `src/sdge_microgrid/eval/metrics.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Consumes: list of per-step `info` dicts from env
- Produces:
  - `critical_survival_rate(infos) -> float`  # % of Pcrit energy met during g==0 hours; 100.0 if no island hours
  - `weekly_net_economic_cost(infos) -> float`  # sum(c_grid + c_deg) over episode (grid cost only when g=1 already in c_grid)
  - `flexible_curtailment_ratio(infos) -> float`  # 100 * sum(u_shed*p_flex*dt) / sum(p_flex*dt)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
from sdge_microgrid.eval.metrics import (
    critical_survival_rate,
    flexible_curtailment_ratio,
    weekly_net_economic_cost,
)


def test_metrics_on_hand_infos():
    infos = [
        {"g": 0.0, "l_crit": 0.5, "p_crit": 2.0, "c_grid": 0.0, "c_deg": 0.1, "u_shed": 0.5, "p_flex": 2.0},
        {"g": 1.0, "l_crit": 0.0, "p_crit": 2.0, "c_grid": 1.0, "c_deg": 0.0, "u_shed": 0.0, "p_flex": 2.0},
    ]
    # island hour: unmet 0.5 of 2.0 => survival = 100*(2-0.5)/2 = 75
    assert abs(critical_survival_rate(infos) - 75.0) < 1e-9
    assert abs(weekly_net_economic_cost(infos) - 1.1) < 1e-9
    # shed energy 0.5*2 / total flex 4 => 25%
    assert abs(flexible_curtailment_ratio(infos) - 25.0) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/eval/__init__.py
from sdge_microgrid.eval.metrics import (
    critical_survival_rate,
    flexible_curtailment_ratio,
    weekly_net_economic_cost,
)

__all__ = [
    "critical_survival_rate",
    "flexible_curtailment_ratio",
    "weekly_net_economic_cost",
]
```

```python
# src/sdge_microgrid/eval/metrics.py
from __future__ import annotations

from sdge_microgrid.constants import DT


def critical_survival_rate(infos: list[dict]) -> float:
    crit_island = 0.0
    unmet = 0.0
    for info in infos:
        if float(info["g"]) < 0.5:
            p_crit = float(info.get("p_crit", 0.0))
            crit_island += p_crit * DT
            unmet += float(info["l_crit"])
    if crit_island <= 0.0:
        return 100.0
    return 100.0 * (crit_island - unmet) / crit_island


def weekly_net_economic_cost(infos: list[dict]) -> float:
    return float(sum(float(i["c_grid"]) + float(i["c_deg"]) for i in infos))


def flexible_curtailment_ratio(infos: list[dict]) -> float:
    shed = 0.0
    total = 0.0
    for info in infos:
        p_flex = float(info.get("p_flex", 0.0))
        u_shed = float(info.get("u_shed", 0.0))
        shed += u_shed * p_flex * DT
        total += p_flex * DT
    if total <= 0.0:
        return 0.0
    return 100.0 * shed / total
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_metrics.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/eval/ tests/test_metrics.py
git commit -m "feat: add survival, cost, and curtailment evaluation metrics"
```

---

### Task 10: Episode runner for policies and baselines

**Agent lane:** E — Eval/Plots  
**Parallel:** after Tasks 8–9

**Files:**
- Create: `src/sdge_microgrid/eval/runner.py`
- Modify: `tests/test_env.py` (or create `tests/test_runner.py`)

**Interfaces:**
- Consumes: env, callable `policy(obs)->action`, metrics
- Produces: `run_episode(env, policy, seed, options) -> EpisodeResult` with `return_`, `infos`, metric fields; `evaluate_policy(env_fn, policy, episodes) -> dict` aggregating means

- [ ] **Step 1: Write the failing test**

```python
# tests/test_runner.py
import gymnasium as gym
import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.baselines.economic import economic_action
from sdge_microgrid.constants import ENV_ID
from sdge_microgrid.eval.runner import run_episode


def test_run_episode_economic(processed_data_dir):
    env = gym.make(ENV_ID, data_dir=str(processed_data_dir), start_hour=0, scenario="normal")
    result = run_episode(env, economic_action, seed=0)
    assert len(result.infos) == 168
    assert isinstance(result.episode_return, float)
    assert 0.0 <= result.critical_survival_rate <= 100.0
    env.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_runner.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/eval/runner.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from sdge_microgrid.eval.metrics import (
    critical_survival_rate,
    flexible_curtailment_ratio,
    weekly_net_economic_cost,
)

Policy = Callable[[np.ndarray], np.ndarray]


@dataclass
class EpisodeResult:
    episode_return: float
    infos: list[dict] = field(default_factory=list)
    critical_survival_rate: float = 100.0
    weekly_net_economic_cost: float = 0.0
    flexible_curtailment_ratio: float = 0.0


def run_episode(
    env,
    policy: Policy,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed, options=options)
    infos: list[dict] = []
    total = 0.0
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        infos.append(info)
        total += float(reward)
        if terminated or truncated:
            break
    return EpisodeResult(
        episode_return=total,
        infos=infos,
        critical_survival_rate=critical_survival_rate(infos),
        weekly_net_economic_cost=weekly_net_economic_cost(infos),
        flexible_curtailment_ratio=flexible_curtailment_ratio(infos),
    )
```

Also update `compute_reward` / env `info` to always include `p_crit` and `p_flex` (already available in `step` — add them explicitly in env info dict if missing):

In `microgrid_env.py` `info` update, ensure:
```python
info = {..., "p_crit": p_crit, "p_flex": p_flex, **rinfo}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_runner.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/eval/runner.py tests/test_runner.py src/sdge_microgrid/env/microgrid_env.py
git commit -m "feat: add deterministic episode runner for policies and baselines"
```

---

### Task 11: TIDE CUDA device helpers and batch launchers

**Agent lane:** Coordinator (single agent; shared by C and D)  
**Parallel:** none — blocks Tasks 12–13  
**Context:** `docs/context/TIDE.md` — use **pytorch-notebook**, default **8 CPU / 32 GB / 1× L40**; do not request A100 GPU-Advanced by default.

**Files:**
- Create: `src/sdge_microgrid/device.py`
- Create: `tests/test_device.py`
- Create: `tide/check_gpu.py`
- Create: `tide/jupyter_bootstrap.sh`
- Create: `tide/launch_ppo_seed.sh`
- Create: `tide/launch_sac_seed.sh`
- Create: `tide/launch_all_seeds.sh`
- Create: `tide/README.md`

**Interfaces:**
- Consumes: `configs/default.yaml` / `configs/tide_l40.yaml` `device` field; PyTorch
- Produces:
  - `resolve_device(requested: str | None = None) -> str` → `"cuda"` if available and requested, else `"cpu"`
  - `require_cuda_for_tide() -> str` → raises if CUDA missing when `SDGE_REQUIRE_CUDA=1`
  - shell launchers that export `CUDA_VISIBLE_DEVICES`, `SDGE_REQUIRE_CUDA=1`, and run one seed job

- [ ] **Step 1: Write the failing test**

```python
# tests/test_device.py
from pathlib import Path
import yaml
from sdge_microgrid.device import resolve_device


def test_tide_config_requests_cuda_and_l40():
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert cfg["device"] == "cuda"
    assert cfg["tide"]["gpu_type"] == "L40"
    assert cfg["tide"]["gpus_per_job"] == 1
    assert cfg["tide"]["avoid_gpu_advanced_a100"] is True


def test_resolve_device_cpu_fallback(monkeypatch):
    import sdge_microgrid.device as D

    monkeypatch.setattr(D.torch.cuda, "is_available", lambda: False)
    assert resolve_device("cuda") == "cpu"
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_cuda_when_available(monkeypatch):
    import sdge_microgrid.device as D

    monkeypatch.setattr(D.torch.cuda, "is_available", lambda: True)
    assert resolve_device("cuda") == "cuda"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_device.py -v`  
Expected: FAIL with import error for `device`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sdge_microgrid/device.py
from __future__ import annotations

import os

import torch


def resolve_device(requested: str | None = None) -> str:
    req = (requested or os.environ.get("SDGE_DEVICE", "cuda")).lower()
    if req == "cpu":
        return "cpu"
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def require_cuda_for_tide() -> str:
    """Hard-fail on TIDE training jobs when CUDA is missing."""
    if os.environ.get("SDGE_REQUIRE_CUDA", "0") != "1":
        return resolve_device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required on TIDE (SDGE_REQUIRE_CUDA=1) but torch.cuda.is_available() is False. "
            "Start a pytorch-notebook session with 1x L40 (see docs/context/TIDE.md)."
        )
    return "cuda"


def cuda_summary() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    idx = torch.cuda.current_device()
    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "current": idx,
        "name": torch.cuda.get_device_name(idx),
        "capability": torch.cuda.get_device_capability(idx),
    }
```

```python
# tide/check_gpu.py
from __future__ import annotations

from sdge_microgrid.device import cuda_summary, require_cuda_for_tide

if __name__ == "__main__":
    print("device:", require_cuda_for_tide())
    print("summary:", cuda_summary())
```

```bash
# tide/jupyter_bootstrap.sh
#!/usr/bin/env bash
# Run inside TIDE JupyterHub pytorch-notebook (1x L40, 8 CPU, 32GB).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -U pip
python -m pip install -e ".[dev]"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a")
PY
PYTHONPATH=src python scripts/generate_synthetic_data.py
```

```bash
# tide/launch_ppo_seed.sh
#!/usr/bin/env bash
# One TIDE batch/interactive job: PPO for a single seed on 1x L40.
set -euo pipefail
SEED="${1:?usage: launch_ppo_seed.sh <seed> [gpu_index]}"
GPU_INDEX="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export SDGE_REQUIRE_CUDA=1
export SDGE_DEVICE=cuda
export PYTHONPATH=src
python tide/check_gpu.py
python scripts/train_ppo.py --config configs/tide_l40.yaml --config-base configs/default.yaml \
  --seed "$SEED" --device cuda
```

```bash
# tide/launch_sac_seed.sh
#!/usr/bin/env bash
set -euo pipefail
SEED="${1:?usage: launch_sac_seed.sh <seed> [gpu_index]}"
GPU_INDEX="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export SDGE_REQUIRE_CUDA=1
export SDGE_DEVICE=cuda
export PYTHONPATH=src
python tide/check_gpu.py
python scripts/train_sac.py --config configs/tide_l40.yaml --config-base configs/default.yaml \
  --seed "$SEED" --device cuda
```

```bash
# tide/launch_all_seeds.sh
#!/usr/bin/env bash
# Fan-out helper for multi-agent / multi-job TIDE sweeps.
# On a 4x L40 node you can run four jobs concurrently with GPU indices 0-3.
# Across the cluster, submit each line as its own batch container job (preferred).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p results/logs
for SEED in 0 1 2 3 4; do
  nohup bash tide/launch_ppo_seed.sh "$SEED" 0 >"results/logs/ppo_seed_${SEED}.log" 2>&1 &
  echo "queued PPO seed=$SEED pid=$!"
  nohup bash tide/launch_sac_seed.sh "$SEED" 0 >"results/logs/sac_seed_${SEED}.log" 2>&1 &
  echo "queued SAC seed=$SEED pid=$!"
done
echo "Launched 10 trainings. Prefer one job per seed on separate TIDE batch containers."
wait
```

```markdown
# tide/README.md

## CSU TIDE GPU training

See [`docs/context/TIDE.md`](../context/TIDE.md).

### Interactive (JupyterHub)
1. Start **Jupyter Stack PyTorch Notebook** (`pytorch-notebook`).
2. Request default shape: **8 CPU, 32 GB RAM, 1× NVIDIA L40** (not A100).
3. Clone/open this repo and run `bash tide/jupyter_bootstrap.sh`.
4. Smoke: `SDGE_REQUIRE_CUDA=1 PYTHONPATH=src python tide/check_gpu.py`
5. Train one seed: `bash tide/launch_ppo_seed.sh 0`

### Batch jobs
Submit **one container job per (algo, seed)** for longer runs and parallelization (10 jobs total).
Each job should use the pytorch image, 1× L40, and `tide/launch_{ppo,sac}_seed.sh <seed>`.

### Multi-agent split
- Lane C owns PPO logs under `results/ppo/` and `results/logs/ppo_*.log`
- Lane D owns SAC logs under `results/sac/` and `results/logs/sac_*.log`
- Do not share a single GPU between Lane C and D jobs; use separate jobs/nodes.
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_device.py -v`  
Expected: PASS  
On TIDE L40 session: `bash tide/jupyter_bootstrap.sh && SDGE_REQUIRE_CUDA=1 PYTHONPATH=src python tide/check_gpu.py`  
Expected: prints `cuda` and an L40 device name

- [ ] **Step 5: Commit**

```bash
chmod +x tide/*.sh
git add src/sdge_microgrid/device.py tests/test_device.py tide/
git commit -m "feat: add TIDE L40 CUDA device helpers and seed launchers"
```

---

### Task 12: PPO training script (CUDA / TIDE)

**Agent lane:** C — PPO Train  
**Parallel:** with Task 13 after Task 11

**Files:**
- Create: `scripts/train_ppo.py`
- Create: `tests/test_train_smoke.py`
- Modify: `README.md` (training / TIDE section) — Lane C may append PPO section only

**Interfaces:**
- Consumes: `configs/default.yaml` + optional `--config` overlay, `resolve_device` / `require_cuda_for_tide`, registered env, SB3 `PPO`
- Produces: `results/ppo/seed_{k}/best_model.zip` and EvalCallback `evaluations.npz`

- [ ] **Step 1: Write a smoke-test that fails without script wiring**

```python
# tests/test_train_smoke.py
from pathlib import Path
import yaml


def test_default_config_has_ppo_block_and_cuda():
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert cfg["ppo"]["batch_size"] == 64
    assert cfg["train_timesteps"] == 1000000
    assert cfg["device"] == "cuda"
```

- [ ] **Step 2: Run test**

Run: `pytest tests/test_train_smoke.py -v`  
Expected: PASS (config already exists); proceed to script

- [ ] **Step 3: Implement training script**

```python
# scripts/train_ppo.py
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID, GAMMA
from sdge_microgrid.device import require_cuda_for_tide, resolve_device


def _load_cfg(base: Path, overlay: Path | None) -> dict:
    cfg = yaml.safe_load(base.read_text())
    if overlay is not None and overlay.exists():
        over = yaml.safe_load(overlay.read_text()) or {}
        # shallow merge + nested tide
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    return cfg


def make_env(data_dir: str, seed: int, scenario: str = "normal"):
    def _thunk():
        env = gym.make(ENV_ID, data_dir=data_dir, scenario=scenario)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _thunk


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-base", default="configs/default.yaml")
    p.add_argument("--config", default=None, help="optional overlay e.g. configs/tide_l40.yaml")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--device", default=None, help="cuda|cpu (default from config/env)")
    args = p.parse_args()
    overlay = Path(args.config) if args.config else None
    cfg = _load_cfg(Path(args.config_base), overlay)
    requested = args.device or cfg.get("device", "cuda")
    device = require_cuda_for_tide() if requested == "cuda" else resolve_device(requested)
    ts = args.timesteps or int(cfg["train_timesteps"])
    out = Path(cfg["results_dir"]) / "ppo" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([make_env(args.data_dir, args.seed)])
    eval_env = DummyVecEnv([make_env(args.data_dir, args.seed + 10_000)])
    model = PPO(
        "MlpPolicy",
        train_env,
        device=device,
        gamma=float(cfg.get("gamma", GAMMA)),
        learning_rate=float(cfg["ppo"]["learning_rate"]),
        n_steps=int(cfg["ppo"]["n_steps"]),
        batch_size=int(cfg["ppo"]["batch_size"]),
        n_epochs=int(cfg["ppo"]["n_epochs"]),
        seed=args.seed,
        verbose=1,
        tensorboard_log=str(out / "tb"),
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out),
        log_path=str(out),
        eval_freq=10_000,
        deterministic=True,
    )
    model.learn(total_timesteps=ts, callback=eval_cb)
    model.save(str(out / "final_model"))
    np.savez(out / "train_meta.npz", seed=args.seed, timesteps=ts, device=device)
    print(f"Saved PPO seed={args.seed} device={device} to {out}")


if __name__ == "__main__":
    main()
```

CPU/local smoke:  
Run: `SDGE_REQUIRE_CUDA=0 PYTHONPATH=src python scripts/train_ppo.py --seed 0 --timesteps 2048 --device cpu`  
Expected: model files under `results/ppo/seed_0/`

TIDE L40 smoke (Lane C agent on cluster):  
Run: `bash tide/launch_ppo_seed.sh 0`  
Expected: `tide/check_gpu.py` shows L40; model under `results/ppo/seed_0/`

Full 5-seed TIDE sweep (parallel batch jobs — prefer 5 separate containers):  
Run: for each seed `0..4`, submit `bash tide/launch_ppo_seed.sh $SEED` as its own TIDE batch job

- [ ] **Step 4: Verify smoke train completes without exception**

- [ ] **Step 5: Commit**

```bash
git add scripts/train_ppo.py tests/test_train_smoke.py
git commit -m "feat: add CUDA PPO training entrypoint for TIDE L40 jobs"
```

---

### Task 13: SAC training script (CUDA / TIDE)

**Agent lane:** D — SAC Train  
**Parallel:** with Task 12 after Task 11 (separate GPUs/jobs)

**Files:**
- Create: `scripts/train_sac.py`
- Modify: `tests/test_train_smoke.py` (append SAC assertions only)

**Interfaces:**
- Same layout as PPO under `results/sac/seed_{k}/`; `device="cuda"` on TIDE

- [ ] **Step 1: Write failing assertion in smoke test for SAC config**

```python
# append to tests/test_train_smoke.py
def test_default_config_has_sac_block():
    from pathlib import Path
    import yaml
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert cfg["sac"]["buffer_size"] == 100000
```

- [ ] **Step 2: Run test**

Run: `pytest tests/test_train_smoke.py::test_default_config_has_sac_block -v`  
Expected: PASS

- [ ] **Step 3: Implement script**

```python
# scripts/train_sac.py
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID, GAMMA
from sdge_microgrid.device import require_cuda_for_tide, resolve_device


def _load_cfg(base: Path, overlay: Path | None) -> dict:
    cfg = yaml.safe_load(base.read_text())
    if overlay is not None and overlay.exists():
        over = yaml.safe_load(overlay.read_text()) or {}
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    return cfg


def make_env(data_dir: str, seed: int, scenario: str = "normal"):
    def _thunk():
        env = gym.make(ENV_ID, data_dir=data_dir, scenario=scenario)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _thunk


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-base", default="configs/default.yaml")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    overlay = Path(args.config) if args.config else None
    cfg = _load_cfg(Path(args.config_base), overlay)
    requested = args.device or cfg.get("device", "cuda")
    device = require_cuda_for_tide() if requested == "cuda" else resolve_device(requested)
    ts = args.timesteps or int(cfg["train_timesteps"])
    out = Path(cfg["results_dir"]) / "sac" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([make_env(args.data_dir, args.seed)])
    eval_env = DummyVecEnv([make_env(args.data_dir, args.seed + 10_000)])
    model = SAC(
        "MlpPolicy",
        train_env,
        device=device,
        gamma=float(cfg.get("gamma", GAMMA)),
        learning_rate=float(cfg["sac"]["learning_rate"]),
        buffer_size=int(cfg["sac"]["buffer_size"]),
        batch_size=int(cfg["sac"]["batch_size"]),
        learning_starts=int(cfg["sac"]["learning_starts"]),
        seed=args.seed,
        verbose=1,
        tensorboard_log=str(out / "tb"),
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out),
        log_path=str(out),
        eval_freq=10_000,
        deterministic=True,
    )
    model.learn(total_timesteps=ts, callback=eval_cb)
    model.save(str(out / "final_model"))
    np.savez(out / "train_meta.npz", seed=args.seed, timesteps=ts, device=device)
    print(f"Saved SAC seed={args.seed} device={device} to {out}")


if __name__ == "__main__":
    main()
```

CPU smoke: `SDGE_REQUIRE_CUDA=0 PYTHONPATH=src python scripts/train_sac.py --seed 0 --timesteps 3000 --device cpu`  
TIDE: `bash tide/launch_sac_seed.sh 0`  
Full sweep: 5 parallel TIDE batch jobs via `tide/launch_sac_seed.sh {0..4}` (Lane D; do not share GPUs with Lane C)

- [ ] **Step 4: Verify smoke train**

- [ ] **Step 5: Commit**

```bash
git add scripts/train_sac.py tests/test_train_smoke.py
git commit -m "feat: add CUDA SAC training entrypoint for TIDE L40 jobs"
```

---

### Task 14: Multi-seed frozen evaluation harness

**Agent lane:** E — Eval/Plots  
**Parallel:** after Lane C∥D models exist (Coordinator gate); CPU OK for frozen rollout

**Files:**
- Create: `scripts/evaluate_all.py`
- Create: `src/sdge_microgrid/eval/sb3_policy.py`

**Interfaces:**
- Consumes: trained model zips, baselines, fixed held-out `start_hour` lists
- Produces: `results/tables/comparison.csv` with columns  
  `controller,seed,scenario,critical_survival_rate,weekly_net_economic_cost,flexible_curtailment_ratio,episode_return`

**Held-out weeks (deterministic):**
- Normal starts: `[100, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600]`
- High-risk starts: `[1980, 2020, 4480, 4520, 6980, 7020, 2100, 4600, 7100, 500]`  
  (aligned with synthetic high-ρ bursts where possible)

- [ ] **Step 1: Write failing test for SB3 policy adapter**

```python
# tests/test_sb3_policy.py
import numpy as np
from sdge_microgrid.eval.sb3_policy import make_sb3_policy


class _Dummy:
    def predict(self, obs, deterministic=True):
        return np.array([0.0, 0.0], dtype=np.float32), None


def test_adapter_returns_action_vector():
    policy = make_sb3_policy(_Dummy())
    a = policy(np.zeros(9, dtype=np.float32))
    assert a.shape == (2,)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sb3_policy.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Implement adapter + evaluate script**

```python
# src/sdge_microgrid/eval/sb3_policy.py
from __future__ import annotations

import numpy as np


def make_sb3_policy(model):
    def _policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(2)

    return _policy
```

```python
# scripts/evaluate_all.py
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import yaml
from stable_baselines3 import PPO, SAC

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.baselines import conservative_action, economic_action
from sdge_microgrid.constants import ENV_ID
from sdge_microgrid.eval.runner import run_episode
from sdge_microgrid.eval.sb3_policy import make_sb3_policy

NORMAL_STARTS = [100, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600]
HIGHRISK_STARTS = [1980, 2020, 4480, 4520, 6980, 7020, 2100, 4600, 7100, 500]


def eval_controller(name, policy, data_dir, seed, rows):
    env = gym.make(ENV_ID, data_dir=data_dir)
    for scenario, starts in (("normal", NORMAL_STARTS), ("highrisk", HIGHRISK_STARTS)):
        for start in starts:
            res = run_episode(
                env,
                policy,
                seed=seed,
                options={"start_hour": start, "scenario": scenario},
            )
            rows.append(
                {
                    "controller": name,
                    "seed": seed,
                    "scenario": scenario,
                    "start_hour": start,
                    "critical_survival_rate": res.critical_survival_rate,
                    "weekly_net_economic_cost": res.weekly_net_economic_cost,
                    "flexible_curtailment_ratio": res.flexible_curtailment_ratio,
                    "episode_return": res.episode_return,
                }
            )
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    seeds = [int(s) for s in args.seeds.split(",")]
    rows: list[dict] = []
    for seed in seeds:
        eval_controller("economic", economic_action, args.data_dir, seed, rows)
        eval_controller("conservative", conservative_action, args.data_dir, seed, rows)
        ppo_path = Path(cfg["results_dir"]) / "ppo" / f"seed_{seed}" / "best_model.zip"
        sac_path = Path(cfg["results_dir"]) / "sac" / f"seed_{seed}" / "best_model.zip"
        if ppo_path.exists():
            model = PPO.load(str(ppo_path))
            eval_controller("ppo", make_sb3_policy(model), args.data_dir, seed, rows)
        if sac_path.exists():
            model = SAC.load(str(sac_path))
            eval_controller("sac", make_sb3_policy(model), args.data_dir, seed, rows)

    out = Path(cfg["results_dir"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run adapter test + baseline-only eval smoke**

Run: `pytest tests/test_sb3_policy.py -v`  
Run: `PYTHONPATH=src python scripts/evaluate_all.py --seeds 0`  
Expected: `results/tables/comparison.csv` with economic/conservative rows

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/eval/sb3_policy.py scripts/evaluate_all.py tests/test_sb3_policy.py
git commit -m "feat: multi-seed frozen eval harness with held-out weeks"
```

---

### Task 15: Plots — learning curves and 72-hour trajectory

**Agent lane:** E — Eval/Plots  
**Parallel:** with Task 16 after Task 14 CSV exists

**Files:**
- Create: `src/sdge_microgrid/eval/plots.py`
- Create: `scripts/plot_results.py`

**Interfaces:**
- Consumes: SB3 `evaluations.npz` under seed dirs; one high-risk episode infos
- Produces:
  1. `results/figures/learning_curves_ppo_sac.png` — mean return ±1 std across seeds
  2. `results/figures/trajectory_72h.png` — SoC, PV, u_shed, g before/during blackout
  3. Print markdown-friendly metric summary table from `comparison.csv`

- [ ] **Step 1: Write failing test for trajectory figure helper**

```python
# tests/test_plots.py
from pathlib import Path
import numpy as np
from sdge_microgrid.eval.plots import plot_trajectory_72h


def test_plot_trajectory_writes_file(tmp_path: Path):
    infos = []
    for t in range(72):
        infos.append(
            {
                "soc": 0.5,
                "p_pv": 1.0,
                "u_shed": 0.0,
                "g": 1.0 if t < 40 else 0.0,
                "p_batt": 0.0,
            }
        )
    out = tmp_path / "traj.png"
    plot_trajectory_72h(infos, out, pv=np.ones(72), title="test")
    assert out.exists() and out.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_plots.py -v`  
Expected: FAIL with import error

- [ ] **Step 3: Implement plotting**

```python
# src/sdge_microgrid/eval/plots.py
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_trajectory_72h(
    infos: list[dict],
    out_path: Path | str,
    *,
    pv: np.ndarray | None = None,
    title: str = "72-hour dispatch",
) -> None:
    n = min(72, len(infos))
    t = np.arange(n)
    soc = np.array([infos[i]["soc"] for i in range(n)])
    ushed = np.array([infos[i]["u_shed"] for i in range(n)])
    g = np.array([infos[i]["g"] for i in range(n)])
    if pv is None:
        pv = np.array([infos[i].get("p_pv", 0.0) for i in range(n)])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, soc, label="SoC")
    axes[0].set_ylabel("SoC")
    axes[0].legend(loc="upper right")
    axes[1].plot(t, pv[:n], label="PV (kW)")
    axes[1].set_ylabel("PV")
    axes[1].legend(loc="upper right")
    axes[2].plot(t, ushed, label="u_shed")
    axes[2].plot(t, g, label="g (grid)", linestyle="--")
    axes[2].set_ylabel("shed / g")
    axes[2].set_xlabel("Hour")
    axes[2].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_learning_curves(results_dir: Path | str, out_path: Path | str) -> None:
    results_dir = Path(results_dir)
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, color in (("ppo", "C0"), ("sac", "C1")):
        curves = []
        for seed_dir in sorted((results_dir / algo).glob("seed_*")):
            ev = seed_dir / "evaluations.npz"
            if not ev.exists():
                continue
            data = np.load(ev)
            curves.append(data["results"].mean(axis=1))
            timesteps = data["timesteps"]
        if not curves:
            continue
        arr = np.vstack(curves)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(timesteps, mean, color=color, label=algo.upper())
        ax.fill_between(timesteps, mean - std, mean + std, color=color, alpha=0.2)
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Eval return")
    ax.legend()
    ax.set_title("Learning curves (mean ± 1 std)")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def summarize_comparison_csv(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return (
        df.groupby(["controller", "scenario"])[
            ["critical_survival_rate", "weekly_net_economic_cost", "flexible_curtailment_ratio"]
        ]
        .agg(["mean", "std"])
        .round(3)
    )
```

```python
# scripts/plot_results.py
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import yaml
from stable_baselines3 import PPO

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.constants import ENV_ID
from sdge_microgrid.eval.plots import plot_learning_curves, plot_trajectory_72h, summarize_comparison_csv
from sdge_microgrid.eval.runner import run_episode
from sdge_microgrid.eval.sb3_policy import make_sb3_policy


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    fig_dir = Path(cfg["results_dir"]) / "figures"
    plot_learning_curves(cfg["results_dir"], fig_dir / "learning_curves_ppo_sac.png")

    # 72h trajectory from best available PPO on a high-risk week
    model_path = Path(cfg["results_dir"]) / "ppo" / "seed_0" / "best_model.zip"
    env = gym.make(ENV_ID, data_dir="data/processed")
    if model_path.exists():
        policy = make_sb3_policy(PPO.load(str(model_path)))
    else:
        from sdge_microgrid.baselines import conservative_action as policy
    res = run_episode(env, policy, seed=0, options={"start_hour": 1980, "scenario": "highrisk"})
    plot_trajectory_72h(res.infos[:72], fig_dir / "trajectory_72h.png", title="72h dispatch (high-risk)")
    env.close()

    table_path = Path(cfg["results_dir"]) / "tables" / "comparison.csv"
    if table_path.exists():
        print(summarize_comparison_csv(table_path))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and plot smoke**

Run: `pytest tests/test_plots.py -v`  
Run: `PYTHONPATH=src python scripts/plot_results.py`  
Expected: figure files created (learning curve may be empty until trainings finish)

- [ ] **Step 5: Commit**

```bash
git add src/sdge_microgrid/eval/plots.py scripts/plot_results.py tests/test_plots.py
git commit -m "feat: add learning-curve and 72-hour trajectory plotting"
```

---

### Task 16: Reward sensitivity analysis

**Agent lane:** B — Risk (with E for CSV layout)  
**Parallel:** with Task 15 after env+baselines ready; may run on TIDE CPU node if desired

**Files:**
- Create: `scripts/reward_sensitivity.py`

**Interfaces:**
- Consumes: env with overridden `w_crit`, `w_flex`; short PPO train or frozen baseline rollout
- Produces: `results/tables/reward_sensitivity.csv` sweeping  
  `w_crit ∈ {10, 25, 50}` × `w_flex ∈ {0.5, 1.5, 3.0}` using conservative + one PPO seed if present

- [ ] **Step 1: Write a small unit-level check that sweep grid is non-empty**

```python
# tests/test_sensitivity_grid.py
from scripts.reward_sensitivity import SWEEP  # prefer moving SWEEP to module if import path bites


def test_sweep_covers_proposal_defaults():
    assert (25.0, 1.5) in SWEEP
```

If importing `scripts.*` is awkward, put:

```python
# src/sdge_microgrid/eval/sensitivity.py
SWEEP = [(wc, wf) for wc in (10.0, 25.0, 50.0) for wf in (0.5, 1.5, 3.0)]
```

and test that instead.

- [ ] **Step 2: Run failing test then implement module**

```python
# src/sdge_microgrid/eval/sensitivity.py
SWEEP = [(wc, wf) for wc in (10.0, 25.0, 50.0) for wf in (0.5, 1.5, 3.0)]
```

```python
# scripts/reward_sensitivity.py
from __future__ import annotations

import csv
from pathlib import Path

import gymnasium as gym
import yaml

import sdge_microgrid.env.register  # noqa: F401
from sdge_microgrid.baselines import conservative_action
from sdge_microgrid.constants import ENV_ID
from sdge_microgrid.eval.runner import run_episode
from sdge_microgrid.eval.sensitivity import SWEEP


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    rows = []
    for w_crit, w_flex in SWEEP:
        env = gym.make(
            ENV_ID,
            data_dir="data/processed",
            w_crit=w_crit,
            w_flex=w_flex,
        )
        res = run_episode(
            env,
            conservative_action,
            seed=0,
            options={"start_hour": 1980, "scenario": "highrisk"},
        )
        rows.append(
            {
                "w_crit": w_crit,
                "w_flex": w_flex,
                "controller": "conservative",
                "critical_survival_rate": res.critical_survival_rate,
                "weekly_net_economic_cost": res.weekly_net_economic_cost,
                "flexible_curtailment_ratio": res.flexible_curtailment_ratio,
                "episode_return": res.episode_return,
            }
        )
        env.close()
    out = Path(cfg["results_dir"]) / "tables" / "reward_sensitivity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run**

Run: `pytest tests/test_sensitivity_grid.py -v`  
Run: `PYTHONPATH=src python scripts/reward_sensitivity.py`  
Expected: CSV with 9 rows

- [ ] **Step 4: Commit**

```bash
git add src/sdge_microgrid/eval/sensitivity.py scripts/reward_sensitivity.py tests/test_sensitivity_grid.py
git commit -m "feat: add w_crit/w_flex reward sensitivity sweep"
```

---

### Task 17: README, hypothesis checks, backup-plan stub

**Agent lane:** Coordinator (merges Lane A–E docs)  
**Parallel:** after Tasks 14–16

**Files:**
- Create/update: `README.md`
- Create: `scripts/check_hypotheses.py`
- Create: `src/sdge_microgrid/baselines/dqn_modes.py` (stub interface only if needed later)

**Hypothesis checks (proposal §4):**
- RL critical survival during outages > 98%
- RL normal-week bills > 15% lower than conservative

```python
# scripts/check_hypotheses.py
from __future__ import annotations

import pandas as pd
from pathlib import Path


def main() -> None:
    df = pd.read_csv("results/tables/comparison.csv")
    high = df[df["scenario"] == "highrisk"]
    normal = df[df["scenario"] == "normal"]
    for ctrl in ("ppo", "sac"):
        if ctrl not in set(df["controller"]):
            print(f"{ctrl}: no rows yet")
            continue
        surv = high[high["controller"] == ctrl]["critical_survival_rate"].mean()
        print(f"{ctrl} highrisk survival mean={surv:.2f}% (target >98)")
        rl_cost = normal[normal["controller"] == ctrl]["weekly_net_economic_cost"].mean()
        cons_cost = normal[normal["controller"] == "conservative"]["weekly_net_economic_cost"].mean()
        if cons_cost != 0:
            red = 100.0 * (cons_cost - rl_cost) / abs(cons_cost)
            print(f"{ctrl} normal-week cost reduction vs conservative={red:.1f}% (target >15)")


if __name__ == "__main__":
    main()
```

**README contents (required sections):**
1. Problem one-liner + env id  
2. Install: `pip install -e ".[dev]"`  
3. Generate data: `python scripts/generate_synthetic_data.py`  
4. Test: `pytest`  
5. **TIDE GPU training:** link `docs/context/TIDE.md` + `tide/README.md`; pytorch-notebook; 8 CPU / 32 GB / 1× L40; `bash tide/launch_all_seeds.sh` or 10 batch jobs  
6. Train PPO/SAC (CUDA) loops and multi-agent lane ownership  
7. Evaluate + plot  
8. Optional real data: NREL PVWatts + OpenEI URLs from proposal references  
9. Backup plan: if continuous control stalls, discretize 6 modes → DQN or fix `g=1`

**Six discrete modes for backup DQN (document in README, implement only if Task 11–12 fail to converge):**
1. Idle `[0,0]`
2. Charge full `[-1,0]`
3. Discharge full `[1,0]`
4. Discharge+shed `[1,0.5]`
5. Reserve+shed `[0,1]`
6. Charge+shed `[-0.5,0.5]`

- [ ] **Step 1: Write README and hypothesis script**
- [ ] **Step 2: Run `pytest` full suite — Expected: all PASS**
- [ ] **Step 3: Commit**

```bash
git add README.md scripts/check_hypotheses.py
git commit -m "docs: add README, hypothesis checks, and backup-plan notes"
```

---

## Milestone mapping (course calendar)

| Weeks | Tasks | Multi-agent / TIDE focus |
|-------|-------|--------------------------|
| 9–10 | Tasks 1–8 | Lane A∥B on env/data/reward/outage/baselines (CPU fine) |
| 11–12 | Tasks 9–13 | Task 11 TIDE CUDA bootstrap; Lane C∥D train PPO/SAC on **L40** (5 seeds each as batch jobs) |
| 13–14 | Tasks 14–16 | Lane E eval/plots; Lane B sensitivity; collect 10 GPU runs |
| 15 | Task 17 + report/slides | Coordinator merges docs; hypothesis checks vs conservative |

---

## Self-review checklist (author)

1. **Spec coverage:** Problem/MDP (Tasks 1–7), baselines (8), TIDE GPU (11), PPO/SAC (12–13), metrics/protocol (9–10, 14), plots (15), sensitivity (16), backup plan (17) — covered.
2. **TIDE:** L40 default, pytorch-notebook, 8/32/1×GPU shape, batch fan-out of 10 jobs, A100 avoided by default — covered via Task 11 + configs.
3. **Multi-agent:** Lanes A–E with ownership, parallel gates, and Coordinator merge rules — covered.
4. **Placeholders:** None intentional; real-data download left optional with synthetic path for CI.
5. **Type consistency:** Obs order length 9; action length 2; info keys `g,l_crit,c_grid,c_deg,u_shed,p_flex,p_crit,soc` used consistently in metrics/plots; train scripts share `device` API.

---

## Execution handoff

Plan updated for **TIDE L40 GPUs** and **multi-agent parallel lanes**. Saved to `docs/superpowers/plans/2026-11-12-sdge-microgrid-psps-rl.md`.

**1. Multi-Agent Subagent-Driven (recommended)** — Coordinator dispatches Lane A∥B after Task 1, then Lane C∥D after Task 11, using subagent-driven-development + dispatching-parallel-agents; task review after each merge; TIDE batch jobs for the 10 CUDA seed runs.

**2. Inline Execution** — Single session executing-plans with explicit parallel checkpoints at the same gates (still launch PPO/SAC seeds as separate TIDE jobs).

Which approach?
