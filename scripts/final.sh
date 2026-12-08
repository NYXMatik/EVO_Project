#!/usr/bin/env bash
# Final experiments for the report. Starts after the overnight chain (scripts/overnight.sh) ends.
# 1. Main comparison: 9 methods x 30 seeds at the standard configuration (population 100, budget 20 000).
# 2. Large configuration (population 1000, budget 400 000): GA + coev + curr seeds 1-4, to be compared
#    with NSGA-II + curr seeds 0-4 (scripts/nsga2_focus.sh).
# 3. "NSGA-II + curr + refinement": population refinement started only from NSGA-II + curr champions.
# 4. Statistics, figures and the comparison with GKL.
set -euo pipefail
export PYTHONPATH=src
OUT=results/v2
until grep -q "done" "$OUT/overnight_log.txt" 2>/dev/null; do sleep 60; done

echo "[$(date +%H:%M)] main comparison: 9 methods x 30 seeds"
python -m ca_evolution.experiment --methods ga nsga2 moead ga_curriculum nsga2_curriculum moead_curriculum \
    ga_coev_curriculum nsga2_coev_curriculum neural_curriculum --runs 30 --out results/final/main
python -m ca_evolution.analysis results/final/main

echo "[$(date +%H:%M)] large configuration: GA + coev + curr, seeds 1-4"
python -m ca_evolution.experiment --methods ga_coev_curriculum --population 1000 --batch-size 500 \
    --budget 400000 --runs 4 --first-seed 1 --log-every 50 --out "$OUT/big_coev"

until grep -q "done" "$OUT/nsga2_focus_log.txt" 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] large configuration: statistics"
mkdir -p results/final/large
cp -r "$OUT/big_mo/nsga2_curriculum" "$OUT/big_coev/ga_coev_curriculum" results/final/large/
python -m ca_evolution.analysis results/final/large

echo "[$(date +%H:%M)] NSGA-II + curr + population refinement (own champions only)"
mkdir -p "$OUT/nsga2_curr_only" && cp -r "$OUT/big_mo/nsga2_curriculum" "$OUT/nsga2_curr_only/"
python -m ca_evolution.refine "$OUT/nsga2_curr_only" --mode population --top 5 --generations 2000     --seed 4 --out results/final/nsga2_curr_refined

echo "[$(date +%H:%M)] comparison with GKL"
python -m ca_evolution.explain results/final/nsga2_curr_refined "$OUT/nsga2_refined" "$OUT/overnight_refined" \
    results/final/large results/final/main --top 4 --out results/final/explain
echo "[$(date +%H:%M)] done"
