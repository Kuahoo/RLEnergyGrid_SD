# PPO Fine-Tune / Survival Training Log

Lane C experiment tracker. Update after each train + `evaluate_all` / `check_hypotheses` run.

**Targets:** high-risk critical survival **>98%**; normal-week cost reduction vs conservative **>15%**.

**Eval commands:**
```bash
PYTHONPATH=src python scripts/evaluate_all.py \
  --config-base configs/default.yaml \
  --config <overlay.yaml> \
  --results-dir <results_dir> \
  --seeds <seeds>

PYTHONPATH=src python scripts/check_hypotheses.py --results-dir <results_dir>
```

---

## Run log

| Date | Run ID | Method | Config / results dir | Seed(s) | Steps | High-risk survival | Normal cost Δ vs cons. | Flex curt. (high-risk) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11 (prior) | `base` | From scratch (normal-heavy) | `configs/default.yaml` → `results/` | 0–4 | 1e6 | ~72–77% | ~40% | ~0% | Cost OK; survival miss. `u_shed≈0`, SoC floor on island. |
| 2026-11-28 | `ft-resume` | Resume fine-tune | `configs/finetune.yaml` → `results_finetune/` | 0–4 PPO | +3e5 | ~77.3% | ~40% | ~0% | Overlay LR/clip/ent **not applied** on `PPO.load` (logs stayed lr=3e-4, clip=0.2). Barely moved survival. |
| 2026-11-28 | `ppo-mix-s0` | From scratch, mix | `configs/ppo_mix.yaml` → `results_ppo_mix/` | 0 | 1e6 | **85.52%** | **24.2%** | **0%** | Cost pass; survival fail. |
| 2026-11-28 | `ppo-mix-s0-b` | Same / re-eval or mild knob bump | `results_ppo_mix/` | 0 | 1e6 | **85.34%** | **22.2%** | **0%** | Flat vs prior. 3 hard starts tank mean (2000≈48%, 4540≈51%, 7000≈55%); other high-risk starts 100%. |
| 2026-11-28 | `ppo-mix-s0-c` | From scratch, mix, **CPU** | `results_ppo_mix/` (`Saved … device=cpu`) | 0 | 1e6 | **85.11%** | **18.1%** | **0%** | Confirmed: curt=0 everywhere. Worst starts 2000≈47%, 4540≈51%, 7000≈54%; other HR starts 100%. Cost 24→22→18%. |
| 2026-11-28 | `ppo-mix-s0-d` | From scratch, **highrisk-only** | `configs/ppo_mix_hr.yaml` → `results_ppo_mix_hr/` | 0 | 1e6 | **81.57%** | **4.9%** | **0%** | Confirmed curt=0. Hard starts **worse**: 4540≈35%, 2000≈39%, 7000≈41% (≈ baseline floor). Other HR starts still 100%. |

**Best so far:** `ppo-mix-s0` (85.5% / 24%). HR-only is a dead end until shedding appears.

---

## Diagnosis (current)

- Reward / curriculum knobs have **not** produced shedding across mix or HR-only runs.
- Survival ≈ **7× 100% + 3 hard windows** (~47–55% at starts **2000, 4540, 7000**).
- Failure mode: `u_shed≈0` → flex served → battery dies → critical shortfall.

### Immediately re-check curt on HR results

```bash
PYTHONPATH=src python - <<'PY'
import pandas as pd
df = pd.read_csv("results_ppo_mix_hr/tables/comparison.csv")
p = df[df.controller=="ppo"]
print(p.groupby("scenario")[["critical_survival_rate","flexible_curtailment_ratio"]].mean())
print(p[p.scenario=="highrisk"].sort_values("critical_survival_rate")[
    ["start_hour","critical_survival_rate","flexible_curtailment_ratio"]
].head(5))
PY
```

### Next — stop blind 1e6 YAML sweeps

If curt is still **0**, the bottleneck is **behavioral / MDP**, not `w_crit` magnitude. Prefer one of:

1. **Action dump** on start 2000 (island hours): mean `u_shed`, `u_batt`, `soc`, `g` — prove the policy never leaves `u_shed≈0`.
2. **Hard constraint / shield** while learning: when `g==0` and projected SoC cannot cover remaining critical, force `u_shed=1` (or clip) so the agent sees surviving trajectories.
3. **Backup from project notes:** discrete modes + DQN, or temporarily simplify to prove shed is learnable.

Do **not** fan out seeds 1–4. Prefer keeping `results_ppo_mix/` Seed 0 as the cost-aware baseline until shedding appears.

**Pass gate:** survival >98% **and** cost Δ >15% **and** high-risk flex curt. >0 on 2000/4540/7000.

---

## Tooling fixes landed (commit `c8378f4`)

- Resume HP overrides via SB3 `custom_objects` / `get_schedule_fn` + `ent_coef` on load.
- `EvalCallback(n_eval_episodes=20)`.
- `evaluate_all.py`: `--config-base` + merge overlays; `check_hypotheses.py`: `--results-dir`.
- Launch: `tide/launch_ppo_mix_seed.sh` → `results_ppo_mix/`.

---

## How to append a run

1. Add a row to the table (date, run ID, config, metrics from `check_hypotheses` + curt from comparison CSV).
2. Note whether you **retrained** or only re-evaluated.
3. If fail: record worst `start_hour`s and whether curt stayed 0.
4. Link any changed YAML values in Notes.
