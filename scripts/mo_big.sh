#!/usr/bin/env bash
# Multiobjective variants on the same large configuration as results/v2/big_coev
# (population 1000, batch 500, budget 400k), so they are compared fairly with GA + coev + curr.
# Numba threads are limited so it shares the CPU with the overnight chain.
set -euo pipefail
export PYTHONPATH=src
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8}
OUT=results/v2
# (runs in parallel with the overnight chain)
echo "[$(date +%H:%M)] multiobjective variants, large configuration"
python -m ca_evolution.experiment --methods nsga2 nsga2_curriculum nsga2_coev_curriculum \
    --population 1000 --batch-size 500 --budget 400000 --runs 2 --log-every 25 --out "$OUT/big_mo"
echo "[$(date +%H:%M)] done"
