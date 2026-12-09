# CSU TIDE GPU training

See [`docs/context/TIDE.md`](../docs/context/TIDE.md).

## Interactive (JupyterHub)

1. Start **Jupyter Stack PyTorch Notebook** (`pytorch-notebook`).
2. Request the default shape: **8 CPU, 32 GB RAM, 1x NVIDIA L40** (not A100).
3. Clone/open this repo and run `bash tide/jupyter_bootstrap.sh`.
4. Smoke: `SDGE_REQUIRE_CUDA=1 PYTHONPATH=src python tide/check_gpu.py`
5. Train one seed: `bash tide/launch_ppo_seed.sh 0` or `bash tide/launch_sac_seed.sh 0`.
6. **PPO mix (from scratch, survival curriculum):** `bash tide/launch_ppo_mix_seed.sh 0`
   → writes under `results_ppo_mix/`. Gate Seed 0 before Seeds 1–4.
7. **Real-data crunch (parallel PPO on CPU):** open
   `notebooks/tide_real_data_parallel_train.ipynb` or:
   `DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_mix_real_parallel.sh 0,2,3,6,7`
   → `results_ppo_mix_real/`. SAC: `tide/launch_sac_real_seed.sh` (1× L40 per seed).
8. **CityLearn Challenge 2023 PPO (CPU parallel):** prepare then
   `DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4`
   → `results_ppo_citylearn2023/` (needs `.venv-citylearn2023` / `CityLearn==2.1b12`).
7. **Fine-tune** (resume path; often ineffective if policy already collapsed):
   `bash tide/launch_finetune_ppo_seed.sh 0` / `bash tide/launch_finetune_sac_seed.sh 0`
   → writes under `results_finetune/`.

### PPO mix eval (after training)

```bash
PYTHONPATH=src python scripts/evaluate_all.py \
  --config-base configs/default.yaml \
  --config configs/ppo_mix.yaml \
  --results-dir results_ppo_mix \
  --seeds 0

PYTHONPATH=src python scripts/check_hypotheses.py --results-dir results_ppo_mix
```

## Batch jobs

Submit **one container job per (algo, seed)** for longer runs and parallelization
(10 jobs total). Each job should use the `pytorch-notebook` image, 1x L40, and
`tide/launch_{ppo,sac}_seed.sh <seed>`.

PPO mix: `tide/launch_ppo_mix_seed.sh <seed>` (prefer 5 separate L40 jobs; or
`bash tide/launch_ppo_mix_all_seeds.sh` only if you accept shared-GPU risk).

Fine-tune fan-out (after base training): `tide/launch_finetune_*_seed.sh` or
`bash tide/launch_finetune_all_seeds.sh` (prefer 10 separate L40 jobs).

## Multi-agent split

- Lane C owns PPO logs under `results/ppo/` and `results/logs/ppo_*.log`
- Lane D owns SAC logs under `results/sac/` and `results/logs/sac_*.log`
- Fine-tunes land in `results_finetune/{ppo,sac}/` — same lane ownership
- PPO mix land in `results_ppo_mix/ppo/` — Lane C
- Do not share a single GPU between Lane C and Lane D jobs; use separate jobs/nodes.
