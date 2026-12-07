#!/usr/bin/env bash
# Overnight run: long large-scale coevolution, then population refinement, then the GKL comparison.
# Usage (from the project root):  bash scripts/overnight.sh
set -euo pipefail
export PYTHONPATH=src
OUT=results/v2

echo "[$(date +%H:%M)] stage 1: GA + coevolution + curriculum, population 1000, 2000 generations, 2 runs"
python -m ca_evolution.experiment --methods ga_coev_curriculum --population 1000 --batch-size 500 \
    --budget 2000000 --runs 2 --log-every 50 --out "$OUT/overnight_coev"

echo "[$(date +%H:%M)] stage 2: population refinement from the best rules found so far"
python -m ca_evolution.refine "$OUT/overnight_coev" "$OUT/big_coev" "$OUT/screen" "$OUT/refined" \
    "$OUT/refined_population" --mode population --top 10 --generations 2000 --seed 2 \
    --out "$OUT/overnight_refined"

echo "[$(date +%H:%M)] stage 3: comparison with GKL"
python -m ca_evolution.explain "$OUT/overnight_refined" "$OUT/overnight_coev" "$OUT/refined_population" \
    --top 3 --out "$OUT/overnight_explain"

echo "[$(date +%H:%M)] done"
