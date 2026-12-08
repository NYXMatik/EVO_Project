# Confirmation run: best rule vs GKL on fresh data

Rule `0001119D51151F17041DFFDF1D13FFD7` (NSGA-II+curr, large config, 5 champions + population refinement; chosen on the
selection set, seed 77). Confirmation set: 100 000 new unbiased configurations (seeds 424242..424251), never used before;
only this one rule tested (no multiple-comparison correction needed).

| rule | accuracy |
|---|---|
| GKL | 0.81409 |
| evolved | 0.81948 |

Paired sign test: only evolved solves 9 766, only GKL solves 9 227, p = 9.5e-05.
Script: [scripts/confirm_vs_gkl.py](../../../scripts/confirm_vs_gkl.py)
