# Risk-Aware Microgrid RL — Design Spec

> Source of truth: `ae696_energy.pdf` (AE 696 Project Proposal, Fall 2026).
> This design restates the proposal as an implementable engineering spec for the implementation plan.

## Goal

Build `SDGEMicrogridPSPS-v0`, a Gymnasium hourly MDP for SDG&E TOU-DR1 solar-plus-storage dispatch under stochastic PSPS outages, then train/compare PPO and SAC against economic and conservative rule baselines on survival, cost, and curtailment metrics.

## Architecture

```
data/raw → preprocess → data/processed (pv, pcrit, pflex, rho traces)
                              ↓
                    SDGEMicrogridEnv (Gymnasium)
                     ├─ tariffs (TOU-DR1)
                     ├─ battery + island physics
                     ├─ PSPS Markov chain
                     └─ risk-aware reward
                              ↓
              baselines | PPO (SB3) | SAC (SB3)
                              ↓
              multi-seed eval → metrics table + plots
```

## MDP (verbatim parameters)

| Symbol | Value |
|--------|-------|
| Δt | 1.0 h |
| E_nom | 27.0 kWh |
| SoC bounds | [0.1, 0.95] |
| P_max | 10.0 kW |
| η | 0.95 |
| c_sell | 0.05 $/kWh |
| c_deg | 0.02 $/kWh |
| w_flex | 1.50 $/kWh |
| w_crit | 25.00 $/kWh |
| T | 168 steps |
| SoC₀ | U(0.3, 0.8) |
| γ | 0.99 |
| c_buy on-peak | 0.691 $/kWh (16:00–21:00) |
| c_buy super off-peak | 0.374 $/kWh |

State \(s_t \in \mathbb{R}^9\): `[SoC, Pcrit, Pflex, Ppv, cbuy, g, ρ, sin(2πh/24), cos(2πh/24)]`.

Action \(a_t \in [-1,1]\times[0,1]\): `[u_batt, u_shed]`, \(P_{batt}=u_{batt} P_{max}\).

## Island / availability clarification

When \(g_t=0\), grid import/export is zero. Available local power is \(P_{avail}=P_{pv}+\max(P_{batt},0)\). Unmet critical energy is \(L_{crit}=\max(P_{crit}-P_{avail},0)\Delta t\). When \(g_t=1\), \(L_{crit}=0\) (grid covers residual).

## Training / eval protocol

- Train PPO and SAC for \(10^6\) steps × 5 seeds on **CSU TIDE NVIDIA L40 GPUs** (`device=cuda`), one batch/container job per `(algo, seed)` (10 jobs). Default shape: 8 CPU / 32 GB RAM / 1× L40; use `pytorch-notebook`. Avoid scarce A100 GPU-Advanced unless justified (`docs/context/TIDE.md`).
- Freeze policies; evaluate 20 held-out episodes/seed (10 normal, 10 high-ρ PSPS weeks).
- Metrics: critical survival %, weekly net economic cost $, flexible curtailment %.
- Outputs: learning curves (±1 std), 72h trajectory plot, comparative table.

## Multi-agent lanes

- **A Env Core (Kaho):** data, env, baselines.
- **B Risk (Deepanshu):** outage Markov, reward, sensitivity.
- **C PPO Train (Kaho):** CUDA PPO seeds on TIDE.
- **D SAC Train (Deepanshu):** CUDA SAC seeds on TIDE (parallel GPUs/jobs with C).
- **E Eval/Plots:** frozen eval, figures, hypotheses.
- **Coordinator:** Task 1 + Task 11 TIDE bootstrap, merge gates, job fan-out.

## Backup plan (if continuous control stalls)

1. Discretize to 6 operating modes + DQN, or
2. Fix \(g_t=1\) and solve grid-tied TOU arbitrage only.
