# Project context — SDG&E Microgrid PSPS RL

AE 696 (Fall 2026): risk-aware RL for residential solar-plus-storage dispatch under **SDG&E TOU-DR1** tariffs and stochastic **PSPS** wildfire shutoffs. Team: Kaho Tran, Deepanshu Zade.

## Goal

Build Gymnasium env `SDGEMicrogridPSPS-v0`, train **PPO** and **SAC** (Stable-Baselines3), compare against **economic** and **conservative** rule baselines on:

1. Critical load survival % (islanded hours)
2. Weekly net economic cost $
3. Flexible load curtailment %

Hypothesis targets: survival **>98%** in outages; normal-week bills **>15%** below conservative.

## Source docs

| Doc | Path |
|-----|------|
| Proposal PDF | `ae696_energy.pdf` |
| Design spec | `docs/superpowers/specs/2026-11-12-sdge-microgrid-psps-design.md` |
| Agentic plan (17 tasks) | `docs/superpowers/plans/2026-11-12-sdge-microgrid-psps-rl.md` |
| TIDE cluster notes | `docs/context/TIDE.md` |
| Step-by-step notebook | `notebooks/sdge_microgrid_tide_walkthrough.ipynb` |

## MDP (hourly)

- **State** \(s \in \mathbb{R}^9\): `[SoC, Pcrit, Pflex, Ppv, cbuy, g, ρ, sin(2πh/24), cos(2πh/24)]`
- **Action** \(a \in [-1,1]\times[0,1]\): `[u_batt, u_shed]`; \(P_{batt}=u_{batt}\cdot 10\) kW (discharge > 0)
- **Key params:** \(E_{nom}=27\) kWh, SoC∈[0.1,0.95], η=0.95, T=168, γ=0.99, SoC₀~U(0.3,0.8)
- **TOU:** on-peak h∈{16..20} → $0.691/kWh; else $0.374; \(c_{sell}=0.05\)
- **Reward weights:** \(c_{deg}=0.02\), \(w_{flex}=1.50\), \(w_{crit}=25\)
- **Island:** g=0 → no grid import/export; \(L_{crit}=\max(P_{crit}-P_{avail},0)\Delta t\), \(P_{avail}=P_{pv}+\max(P_{batt},0)\)
- **Outage:** ρ-driven two-state Markov chain (~24–48 h island mean)
- **Conservative baseline:** halt TOU discharge when ρ≥0.25

## Repo layout (implemented)

```
src/sdge_microgrid/   # env, physics, reward, outage, data, baselines, eval, device
scripts/              # generate_synthetic_data, train_ppo/sac, evaluate_all, plots, …
tide/                 # L40 CUDA helpers + per-seed launchers
configs/              # default.yaml (1e6 steps), tide_l40.yaml overlay
tests/                # pytest suite (CPU OK)
notebooks/            # TIDE walkthrough notebook
data/processed/       # synthetic yearly traces
results/              # models, tables, figures (gitignored runs)
```

## Compute — CSU TIDE

- Image: **pytorch-notebook**
- Default shape: **8 CPU / 32 GB / 1× NVIDIA L40** (avoid scarce A100)
- Train: `device=cuda`; one batch job per `(algo, seed)` → **10 jobs** (PPO+SAC × seeds 0–4)
- Launch: `tide/launch_ppo_seed.sh`, `tide/launch_sac_seed.sh`, `tide/launch_all_seeds.sh`
- Local/CI: CPU smoke OK; `SDGE_REQUIRE_CUDA=1` hard-fails without GPU on TIDE jobs

## Multi-agent lanes

| Lane | Owner map | Owns |
|------|-----------|------|
| A Env Core | Kaho | data, env, tariffs, physics, baselines |
| B Risk | Deepanshu | reward, outage, sensitivity |
| C PPO | Kaho | `scripts/train_ppo.py`, `results/ppo/` |
| D SAC | Deepanshu | `scripts/train_sac.py`, `results/sac/` |
| E Eval | both | metrics, eval harness, plots, hypotheses |
| Coordinator | — | bootstrap, Task 11 TIDE device, merge gates |

Parallel gates: after Task 1 → A∥B; after Task 11 → C∥D on separate GPUs; E after models land.

## How to run (quick)

```bash
pip install -e ".[dev]"
PYTHONPATH=src python scripts/generate_synthetic_data.py
pytest
# TIDE notebook walkthrough (SMOKE=True for short trains):
#   notebooks/sdge_microgrid_tide_walkthrough.ipynb
# Full protocol on TIDE:
bash tide/launch_ppo_seed.sh 0   # … seeds 0-4 + SAC
PYTHONPATH=src python scripts/evaluate_all.py --seeds 0,1,2,3,4
PYTHONPATH=src python scripts/plot_results.py
```

## Fine-tune for survival (next training)

Base CUDA 1e6-step runs in `results/` met the **cost** hypothesis (~40% vs conservative) but missed **>98% high-risk survival** (~72–78%). Failure mode: islanded SoC hits the 0.1 floor with `u_shed≈0`.

Fixes landed for the next run:
- Train curriculum: `scenario: mix` with `highrisk_prob` (was effectively normal-only)
- Island PV surplus charging allowed (no grid import)
- Critical-first island power allocation + cheaper island shed (`w_flex_island`)
- Reserve shaping (`w_reserve`) when ρ high / islanded
- Resume fine-tune (`configs/finetune.yaml` → `results_finetune/`) did **not** move high-risk survival (~+0.2%); overlay HPs were not applied on `PPO.load`
- **Preferred next train:** from-scratch mix PPO via `configs/ppo_mix.yaml` → `results_ppo_mix/` (`tide/launch_ppo_mix_seed.sh`)

```bash
# Gate Seed 0 first, then seeds 1-4 on separate L40 jobs
bash tide/launch_ppo_mix_seed.sh 0
PYTHONPATH=src python scripts/evaluate_all.py \
  --config-base configs/default.yaml --config configs/ppo_mix.yaml \
  --results-dir results_ppo_mix --seeds 0
PYTHONPATH=src python scripts/check_hypotheses.py --results-dir results_ppo_mix
```

## Status notes

- Package and plan are in place; notebook is the interactive path for TIDE.
- `results/` holds completed 1e6-step CUDA base models; `results_finetune/` is resumed fine-tunes; `results_ppo_mix/` is from-scratch survival PPO.
- **Next data plan:** switch experiments to real San Diego PV/load — see [`docs/superpowers/plans/2026-12-08-real-san-diego-data.md`](docs/superpowers/plans/2026-12-08-real-san-diego-data.md). Keep synthetic for CI; ρ may stay synthetic (Option A) until a fire-weather series is wired.
- Backup if continuous control stalls: 6 discrete modes + DQN, or fix g=1 (grid-tied TOU only).
