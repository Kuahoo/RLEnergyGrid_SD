#!/usr/bin/env bash
# Short fine-tune hyperparameter smokes before committing to long runs.
#
# Default: seed 0, 8192 steps, resume from FT1 (or base if unset).
# Each trial writes its own results dir and is eval'd + audit-logged.
#
#   # from FT1 checkpoints:
#   RESUME_RESULTS_DIR=results_ppo_citylearn2023_ft \
#     bash tide/launch_ppo_citylearn2023_ft_sweep.sh
#
#   # from base PPO:
#   RESUME_RESULTS_DIR=results_ppo_citylearn2023 \
#     bash tide/launch_ppo_citylearn2023_ft_sweep.sh
#
#   # custom grid (space-separated trials: w_surv,w_bill,lr):
#   TRIALS="10,0.1,1e-4 50,0.05,5e-5 100,0.01,5e-5 200,0.0,3e-5" \
#   TIMESTEPS=16384 SEED=0 \
#     bash tide/launch_ppo_citylearn2023_ft_sweep.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-0}"
DEVICE="${DEVICE:-cpu}"
TIMESTEPS="${TIMESTEPS:-8192}"
RESUME_ROOT="${RESUME_RESULTS_DIR:-results_ppo_citylearn2023_ft}"
SWEEP_ROOT="${SWEEP_RESULTS_DIR:-results_ppo_citylearn2023_ft_sweep}"
SCHEMA="${CITYLEARN_SCHEMA:-data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json}"

# w_surv,w_bill,lr
TRIALS="${TRIALS:-10,0.1,1e-4 50,0.05,5e-5 100,0.01,5e-5 200,0.0,3e-5}"

mkdir -p "$SWEEP_ROOT/logs"
export PYTHONUNBUFFERED=1
export CITYLEARN_SCHEMA="$SCHEMA"
export RESUME_RESULTS_DIR="$RESUME_ROOT"

echo "FT sweep seed=$SEED timesteps=$TIMESTEPS resume=$RESUME_ROOT → $SWEEP_ROOT"
echo "Trials: $TRIALS"

summary_csv="$SWEEP_ROOT/sweep_summary.csv"
if [[ ! -f "$summary_csv" ]]; then
  echo "trial_id,w_surv,w_bill,lr,timesteps,seed,survival,bill,island_hours,results_dir" >"$summary_csv"
fi

for trial in $TRIALS; do
  IFS=',' read -r W_SURV W_BILL FT_LR <<<"$trial"
  tag="wsurv${W_SURV}_wbill${W_BILL}_lr${FT_LR}_t${TIMESTEPS}"
  tag="${tag//./p}"   # 0.05 → 0p05 for safer paths
  out="$SWEEP_ROOT/$tag"
  log="$SWEEP_ROOT/logs/${tag}_seed_${SEED}.log"
  echo "→ trial $tag  (w_surv=$W_SURV w_bill=$W_BILL lr=$FT_LR) log=$log"

  RESULTS_DIR="$out" W_SURV="$W_SURV" W_BILL="$W_BILL" FT_LR="$FT_LR" \
    bash tide/launch_ppo_citylearn2023_finetune_seed.sh "$SEED" "$DEVICE" "$TIMESTEPS" \
    >"$log" 2>&1

  # Eval this trial (single seed, skip baseline for speed)
  bash scripts/run_citylearn2023.sh scripts/evaluate_citylearn2023.py \
    --results-dir "$out" --seeds "$SEED" --device "$DEVICE" --skip-baseline \
    >>"$log" 2>&1

  metrics="$out/metrics_seed_${SEED}.json"
  if [[ -f "$metrics" ]]; then
    read -r surv bill isl < <(
      bash scripts/run_citylearn2023.sh -c "
import json
m=json.load(open('$metrics'))
print(m['critical_survival_rate'], m['weekly_net_economic_cost'], m['island_hours'])
" 2>/dev/null | tail -n 1
    )
  else
    surv=""; bill=""; isl=""
  fi
  echo "$tag,$W_SURV,$W_BILL,$FT_LR,$TIMESTEPS,$SEED,$surv,$bill,$isl,$out" >>"$summary_csv"
  echo "  survival=${surv:-?} bill=${bill:-?} → $out"
done

echo "Done. Summary: $summary_csv"
echo "Pick best survival (or bill tradeoff), then long-run:"
echo "  RESUME_RESULTS_DIR=$RESUME_ROOT RESULTS_DIR=results_ppo_citylearn2023_ft2 \\"
echo "  W_SURV=<best> W_BILL=<best> FT_LR=<best> TIMESTEPS=100000 \\"
echo "  DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_citylearn2023_finetune_parallel.sh 0,1,2,3,4"
