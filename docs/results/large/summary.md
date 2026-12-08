# Results

Configuration: population 1000, batch 500, budget 400 000, seeds 0-4 (paired), validation 1000, test 10 000, N = 149, r = 3.

## Summary

Test accuracy of each run's champion; 'escaped' = runs whose champion beats 0.55, i.e. did not get stuck at a trivial ~0.5 'always the same answer' rule.

| method | runs | mean ± std | median | best | escaped | mean final hypervolume (validation) |
|---|---|---|---|---|---|---|
| GA+coev+curr | 5 | 0.7687 ± 0.0446 | 0.7814 | 0.8024 | 5/5 | 0.8570 |
| GA+curr | 5 | 0.7025 ± 0.0374 | 0.6930 | 0.7662 | 5/5 | 0.7624 |
| NSGA-II+curr | 5 | 0.8005 ± 0.0058 | 0.7980 | 0.8067 | 5/5 | 0.8934 |

Reference (hand-designed) rules on the same test set:

- all zeros: 0.4957
- all ones: 0.5043
- local majority: 0.0000
- GKL: 0.8124

Best champion of each method (hex, Mitchell et al. convention):

- GA+coev+curr (seed 3, 0.8024): `0001119F0317155D1741FFF7091FFF5F`
- GA+curr (seed 0, 0.7662): `110151401187137319077F3FDD7F5777`
- NSGA-II+curr (seed 2, 0.8067): `00210945111507DF1057FFDF17175FD7`

## Statistical tests (champion test accuracy)

Kruskal-Wallis over all methods: H = 9.060, p = 0.01078

Independent samples: Mann-Whitney U (two-sided, Holm-corrected) and the Vargha-Delaney A12 effect size (A12 = P(first > second); 0.5 = no effect, >0.64 medium, >0.71 large).
Paired by seed (same initial population and validation set): sign test and Wilcoxon signed-rank.

| comparison | A12 | Mann-Whitney p (Holm) | sign test wins | sign test p | Wilcoxon p |
|---|---|---|---|---|---|
| GA+coev+curr vs GA+curr | 0.920 | 0.06349 | 5:0 | 0.0625 | 0.0625 |
| GA+coev+curr vs NSGA-II+curr | 0.240 | 0.2222 | 2:3 | 1 | 0.3125 |
| GA+curr vs NSGA-II+curr | 0.000 | 0.02381 | 0:5 | 0.0625 | 0.0625 |

## Best champions compared on the same test configurations (paired sign test, McNemar-style)

| comparison | configs only first solves | only second solves | p |
|---|---|---|---|
| best GA+coev+curr vs best GA+curr | 1427 | 1065 | 4.354e-13 |
| best GA+coev+curr vs best NSGA-II+curr | 1055 | 1098 | 0.3654 |
| best GA+curr vs best NSGA-II+curr | 1071 | 1476 | 1.042e-15 |

## Figures

![accuracy](accuracy_boxplot.png)
![convergence](convergence.png)
![objective space](objective_space.png)
![space-time](space_time.png)