# SDG&E Microgrid PSPS RL

Risk-aware solar-plus-storage dispatch under SDG&E TOU-DR1 tariffs and stochastic
PSPS outages. Gymnasium environment id: **`SDGEMicrogridPSPS-v0`**.

Hourly MDP: battery (27 kWh, 10 kW, eta 0.95), TOU-DR1 buy prices, a rho-driven
two-state grid Markov chain, and a reward penalizing grid cost, degradation,
flexible-load shedding, and unmet critical load. PPO and SAC (Stable-Baselines3)
are compared against economic and conservative rule baselines on critical
survival, weekly net cost, and flexible curtailment.

Design spec: [`docs/superpowers/specs/2026-11-12-sdge-microgrid-psps-design.md`](docs/superpowers/specs/2026-11-12-sdge-microgrid-psps-design.md)
Implementation plan: [`docs/superpowers/plans/2026-11-12-sdge-microgrid-psps-rl.md`](docs/superpowers/plans/2026-11-12-sdge-microgrid-psps-rl.md)

## Install

```bash
python -m pip install -e ".[dev]"
```

## Generate data

```bash
PYTHONPATH=src python scripts/generate_synthetic_data.py
```

Writes deterministic synthetic San Diego traces to `data/processed/`
(`pv.npy`, `pcrit.npy`, `pflex.npy`, `rho_normal.npy`, `rho_highrisk.npy`).

## Test

```bash
pytest
```

CPU-only; training smoke tests fall back to CPU when CUDA is unavailable.

## TIDE GPU training

Full training runs on **CSU TIDE** NVIDIA **L40** GPUs with `device: cuda`:
`pytorch-notebook` image, default shape **8 CPU / 32 GB RAM / 1x L40**. Do not
request the scarce A100 (GPU-Advanced) unless justified.
See [`docs/context/TIDE.md`](docs/context/TIDE.md) and [`tide/README.md`](tide/README.md).

```bash
bash tide/jupyter_bootstrap.sh          # inside the notebook: install + generate data
SDGE_REQUIRE_CUDA=1 PYTHONPATH=src python tide/check_gpu.py
bash tide/launch_ppo_seed.sh 0          # one seed, one L40
bash tide/launch_sac_seed.sh 0
bash tide/launch_all_seeds.sh           # convenience fan-out (prefer 10 batch jobs)
```

The protocol is 1e6 steps x 5 seeds for each algorithm (10 runs). Preferred on
TIDE: **one container job per `(algo, seed)`**, each with 1x L40.

## Train locally (CPU smoke)

```bash
PYTHONPATH=src python scripts/train_ppo.py --seed 0 --timesteps 2048 --device cpu
PYTHONPATH=src python scripts/train_sac.py --seed 0 --timesteps 3000 --device cpu
```

`--config-base` selects the base YAML and `--config` an optional overlay
(`configs/tide_l40.yaml`). Models land in `results/{ppo,sac}/seed_{k}/`
(`best_model.zip` from `EvalCallback`, `final_model.zip`, `evaluations.npz`).

### Multi-agent lane ownership

| Lane | Owns |
|------|------|
| A Env Core | `constants`, `tariffs`, `physics`, `data/`, `env/`, `baselines/` |
| B Risk | `reward`, `outage`, reward sensitivity |
| C PPO | `results/ppo/`, PPO training runs |
| D SAC | `results/sac/`, SAC training runs |
| E Eval/Plots | `eval/`, evaluation, figures, hypotheses |

## Evaluate and plot

```bash
PYTHONPATH=src python scripts/evaluate_all.py --seeds 0,1,2,3,4
PYTHONPATH=src python scripts/plot_results.py
PYTHONPATH=src python scripts/reward_sensitivity.py
PYTHONPATH=src python scripts/check_hypotheses.py
```

Outputs:

- `results/tables/comparison.csv` — per-controller, per-seed, per-scenario metrics
- `results/tables/reward_sensitivity.csv` — `w_crit x w_flex` sweep
- `results/figures/learning_curves_ppo_sac.png` — mean +/- 1 std across seeds
- `results/figures/trajectory_72h.png` — SoC, PV, shedding, grid availability

Hypothesis checks (proposal section 4): RL critical survival during outages > 98%,
RL normal-week bills > 15% lower than the conservative baseline.

> The artifacts currently under `results/` are **CPU smoke output** (seed 0,
> 2,560 PPO / 3,000 SAC steps), not the 1e6-step x 5-seed protocol. They prove
> the pipeline end to end; their hypothesis numbers are not experimental
> findings. Regenerate on TIDE, then rerun the evaluation commands above.

## Real San Diego data (planned default for experiments)

Plan: [`docs/superpowers/plans/2026-12-08-real-san-diego-data.md`](docs/superpowers/plans/2026-12-08-real-san-diego-data.md).

1. Place NREL PVWatts + OpenEI TMY3 CSVs in `data/raw/` (gitignored).
2. Build `data/processed_real/` via `scripts/build_real_processed.py`
   (parsers in `sdge_microgrid.data.preprocess`).
3. Point training/eval at `data_dir: data/processed_real` (config overlay).

Until that pipeline is fully real (PV still may be proxy), the **default** path remains synthetic
(`generate_synthetic_data.py` → `data/processed/`) so tests/CI need no network.
PPO results under `results_ppo_mix/` were trained on **synthetic** traces.

## CityLearn Option B (official Challenge 2023 + SDG&E TOU)

Uses the **official CityLearn Challenge 2023** stack
([refs](https://www.citylearn.net/references.html)):

- `pip install 'CityLearn==2.1b12'`
- Dataset DOI: https://doi.org/10.18738/T8/SXFWTI (`citylearn_challenge_2023_phase_*`)
- Keeps Challenge **stochastic power outages** as PSPS
- Overwrites `pricing.csv` with **SDG&E TOU-DR1**

```bash
# Recommended: Python 3.10 venv (2.1b12 pins old pandas wheels)
# See scripts/run_citylearn2023.sh for a helper, or:
pip install 'CityLearn==2.1b12'
PYTHONPATH=src python scripts/prepare_citylearn_2023_sdge.py --smoke
# schema: data/raw/citylearn_challenge_2023_sdge/schema.json
# config: configs/citylearn_2023_sdge.yaml
```

Python (CityLearn==2.1b12 returns gym-style `reset`/`step`):

```python
from sdge_microgrid.citylearn_bridge import make_citylearn_env, sample_action
env = make_citylearn_env()
obs = env.reset()  # not (obs, info)
obs, reward, done, info = env.step(sample_action(env))
```

This is a **parallel** `CityLearnEnv` path, not a drop-in for `SDGEMicrogridPSPS-v0`.

**TIDE — PPO all seeds (CPU parallel):**
```bash
# once per machine (repairs numpy/pandas ABI issues too):
bash scripts/bootstrap_citylearn2023_venv.sh
source .venv-citylearn2023/bin/activate

DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4
```
Uses committed schema `data/citylearn_challenge_2023_phase_2_local_evaluation/`.  
Single seed: `bash tide/launch_ppo_citylearn2023_seed.sh 0`  
Results: `results_ppo_citylearn2023/seed_<n>/`  
If jobs fail, check `results_ppo_citylearn2023/logs/*.log` (parallel launcher now prints tails).

## Backup plan

If continuous control stalls: (1) discretize to six operating modes and train DQN,
or (2) fix grid availability `g_t = 1` and solve grid-tied TOU arbitrage only.

Six backup modes `[u_batt, u_shed]`:

| # | Mode | Action |
|---|------|--------|
| 1 | Idle | `[0, 0]` |
| 2 | Charge full | `[-1, 0]` |
| 3 | Discharge full | `[1, 0]` |
| 4 | Discharge + shed | `[1, 0.5]` |
| 5 | Reserve + shed | `[0, 1]` |
| 6 | Charge + shed | `[-0.5, 0.5]` |
