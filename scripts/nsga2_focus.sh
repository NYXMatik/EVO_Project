#!/usr/bin/env bash
# Focus on NSGA-II + curriculum, the best method at the large configuration:
# 1. population refinement from the best rules found so far (including the NSGA-II+curr champion);
# 2. more independent NSGA-II+curr runs at the large configuration (population 1000, budget 400k).
set -euo pipefail
export PYTHONPATH=src
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8}
OUT=results/v2

echo "[$(date +%H:%M)] population refinement including the NSGA-II+curr champion"
python -m ca_evolution.refine "$OUT/big_mo" "$OUT/overnight_coev" "$OUT/big_coev" "$OUT/screen" "$OUT/refined" \
    "$OUT/refined_population" "$OUT/refined_population2" --mode population --top 10 --generations 2000 --seed 3 \
    --out "$OUT/nsga2_refined"

echo "[$(date +%H:%M)] more NSGA-II+curr runs, large configuration"
python -m ca_evolution.experiment --methods nsga2_curriculum --population 1000 --batch-size 500 \
    --budget 400000 --runs 4 --first-seed 1 --log-every 25 --out "$OUT/big_mo"
echo "[$(date +%H:%M)] done"
