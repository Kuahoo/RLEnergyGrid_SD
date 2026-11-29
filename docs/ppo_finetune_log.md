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

**Trend:** survival stuck ~85%; cost Δ eroding toward the 15% floor. **Stop rule hit** — three mix runs with curt=0. Next: `ppo-mix-s0-d` via `configs/ppo_mix_hr.yaml` (high-risk-only curriculum).

---

## Diagnosis (current)

- Policy historically **never sheds** (`flexible_curtailment_ratio = 0`). Re-confirm after `ppo-mix-s0-c`.
- Survival mean ≈ average of **7× 100%** and **3 hard PSPS windows** (`start_hour` **2000, 4540, 7000**).
- Failure mode: serve all flex → battery depletes → critical shortfall with `u_shed≈0`.

### Do this before another full train

```bash
# 1) Confirm curt + worst starts for latest comparison.csv
PYTHONPATH=src python - <<'PY'
import pandas as pd
df = pd.read_csv("results_ppo_mix/tables/comparison.csv")
p = df[df.controller=="ppo"]
print(p.groupby("scenario")[["critical_survival_rate","flexible_curtailment_ratio"]].mean())
print(p[p.scenario=="highrisk"].sort_values("critical_survival_rate")[
    ["start_hour","critical_survival_rate","flexible_curtailment_ratio"]
].head(5))
PY
```

### Next experiment (`ppo-mix-s0-d`) — `configs/ppo_mix_hr.yaml`

High-risk-only weeks + stronger shed/explore incentives. Writes `results_ppo_mix_hr/`.

```bash
PYTHONPATH=src python scripts/train_ppo.py \
  --config-base configs/default.yaml \
  --config configs/ppo_mix_hr.yaml \
  --seed 0 --device cpu

PYTHONPATH=src python scripts/evaluate_all.py \
  --config-base configs/default.yaml \
  --config configs/ppo_mix_hr.yaml \
  --results-dir results_ppo_mix_hr --seeds 0

PYTHONPATH=src python scripts/check_hypotheses.py --results-dir results_ppo_mix_hr
```

**Success signal before caring about mean survival:** high-risk `flexible_curtailment_ratio > 0` on starts 2000/4540/7000.

**Pass gate (Seed 0):** survival >98% **and** cost Δ >15% **and** high-risk flex curt. >0 → then seeds 1–4 (likely back on `mix` after HR policy learns to shed).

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
