# Results

Configuration: {"runs": 30, "first_seed": 0, "budget": 20000, "population": 100, "log_every": 0, "batch_size": 100, "validation_size": 1000, "test_size": 10000, "n_cells": 149, "radius": 3}

## Summary

Test accuracy of each run's champion; 'escaped' = runs whose champion beats 0.55, i.e. did not get stuck at a trivial ~0.5 'always the same answer' rule.

| method | runs | mean ± std | median | best | escaped | mean final hypervolume (validation) |
|---|---|---|---|---|---|---|
| GA | 30 | 0.6316 ± 0.0545 | 0.6513 | 0.6802 | 26/30 | 0.5315 |
| GA+coev+curr | 30 | 0.6120 ± 0.0893 | 0.6351 | 0.7505 | 21/30 | 0.4493 |
| GA+curr | 30 | 0.5885 ± 0.0824 | 0.6375 | 0.7576 | 17/30 | 0.3492 |
| MOEA/D | 30 | 0.6508 ± 0.0141 | 0.6500 | 0.6945 | 30/30 | 0.6926 |
| MOEA/D+curr | 30 | 0.6458 ± 0.0208 | 0.6474 | 0.7291 | 30/30 | 0.6727 |
| Neuro-ES+curr | 30 | 0.6661 ± 0.0296 | 0.6590 | 0.7579 | 30/30 | 0.5555 |
| NSGA-II | 30 | 0.6836 ± 0.0415 | 0.6636 | 0.7826 | 30/30 | 0.6947 |
| NSGA-II+coev+curr | 30 | 0.6676 ± 0.0335 | 0.6582 | 0.7628 | 30/30 | 0.7305 |
| NSGA-II+curr | 30 | 0.6895 ± 0.0531 | 0.6584 | 0.7911 | 30/30 | 0.7329 |

Reference (hand-designed) rules on the same test set:

- all zeros: 0.4957
- all ones: 0.5043
- local majority: 0.0000
- GKL: 0.8124

Best champion of each method (hex, Mitchell et al. convention):

- GA (seed 3, 0.6802): `0704417745082F7367FF0DBB27F9DFF7`
- GA+coev+curr (seed 5, 0.7505): `03020202393506B5135F1357534DFFFF`
- GA+curr (seed 10, 0.7576): `040120041E06153F0795D3FFFD7F55FF`
- MOEA/D (seed 6, 0.6945): `0024227535437B73508B35D5FBCFF3D7`
- MOEA/D+curr (seed 8, 0.7291): `10403028703720371743188F715BFFFF`
- Neuro-ES+curr (seed 10, 0.7579): `10141155115155D751D555F755D7D7D7`
- NSGA-II (seed 24, 0.7826): `05041547020013151F3F577D1F7F7FFF`
- NSGA-II+coev+curr (seed 27, 0.7628): `01440404004C011F1B57A65737F7FFFF`
- NSGA-II+curr (seed 16, 0.7911): `050040600400173F15CF5FFFD5F37F7F`

## Statistical tests (champion test accuracy)

Kruskal-Wallis over all methods: H = 65.210, p = 4.387e-11

Independent samples: Mann-Whitney U (two-sided, Holm-corrected) and the Vargha-Delaney A12 effect size (A12 = P(first > second); 0.5 = no effect, >0.64 medium, >0.71 large).
Paired by seed (same initial population and validation set): sign test and Wilcoxon signed-rank.

| comparison | A12 | Mann-Whitney p (Holm) | sign test wins | sign test p | Wilcoxon p |
|---|---|---|---|---|---|
| GA vs GA+coev+curr | 0.620 | 1 | 17:12 | 0.4583 | 0.2386 |
| GA vs GA+curr | 0.637 | 0.8986 | 19:7 | 0.02896 | 0.004628 |
| GA vs MOEA/D | 0.481 | 1 | 15:15 | 1 | 0.3492 |
| GA vs MOEA/D+curr | 0.580 | 1 | 18:12 | 0.3616 | 0.8451 |
| GA vs Neuro-ES+curr | 0.291 | 0.1057 | 7:23 | 0.005223 | 0.003744 |
| GA vs NSGA-II | 0.193 | 0.001436 | 6:24 | 0.001431 | 6.287e-05 |
| GA vs NSGA-II+coev+curr | 0.308 | 0.1867 | 8:22 | 0.01612 | 0.002033 |
| GA vs NSGA-II+curr | 0.278 | 0.0684 | 9:21 | 0.04277 | 0.001232 |
| GA+coev+curr vs GA+curr | 0.552 | 1 | 17:11 | 0.3449 | 0.2188 |
| GA+coev+curr vs MOEA/D | 0.330 | 0.3852 | 10:20 | 0.09874 | 0.02085 |
| GA+coev+curr vs MOEA/D+curr | 0.392 | 1 | 13:17 | 0.5847 | 0.09195 |
| GA+coev+curr vs Neuro-ES+curr | 0.254 | 0.02482 | 6:24 | 0.001431 | 0.006195 |
| GA+coev+curr vs NSGA-II | 0.184 | 0.0009065 | 4:26 | 5.948e-05 | 6.287e-05 |
| GA+coev+curr vs NSGA-II+coev+curr | 0.242 | 0.01479 | 6:24 | 0.001431 | 0.0006666 |
| GA+coev+curr vs NSGA-II+curr | 0.225 | 0.007238 | 10:20 | 0.09874 | 0.001232 |
| GA+curr vs MOEA/D | 0.351 | 0.7087 | 13:17 | 0.5847 | 0.008705 |
| GA+curr vs MOEA/D+curr | 0.387 | 1 | 11:19 | 0.2005 | 0.009301 |
| GA+curr vs Neuro-ES+curr | 0.201 | 0.002177 | 6:24 | 0.001431 | 8.857e-05 |
| GA+curr vs NSGA-II | 0.139 | 5.792e-05 | 4:26 | 5.948e-05 | 9.984e-07 |
| GA+curr vs NSGA-II+coev+curr | 0.206 | 0.002782 | 7:23 | 0.005223 | 0.000189 |
| GA+curr vs NSGA-II+curr | 0.213 | 0.003986 | 5:25 | 0.0003249 | 3.254e-05 |
| MOEA/D vs MOEA/D+curr | 0.622 | 1 | 20:10 | 0.09874 | 0.221 |
| MOEA/D vs Neuro-ES+curr | 0.296 | 0.12 | 8:22 | 0.01612 | 0.01853 |
| MOEA/D vs NSGA-II | 0.179 | 0.0006784 | 5:25 | 0.0003249 | 0.0002563 |
| MOEA/D vs NSGA-II+coev+curr | 0.277 | 0.06834 | 8:22 | 0.01612 | 0.004533 |
| MOEA/D vs NSGA-II+curr | 0.279 | 0.0684 | 10:20 | 0.09874 | 0.004338 |
| MOEA/D+curr vs Neuro-ES+curr | 0.229 | 0.008272 | 7:23 | 0.005223 | 0.003744 |
| MOEA/D+curr vs NSGA-II | 0.141 | 6.509e-05 | 5:25 | 0.0003249 | 1.824e-05 |
| MOEA/D+curr vs NSGA-II+coev+curr | 0.227 | 0.007883 | 6:24 | 0.001431 | 0.0004895 |
| MOEA/D+curr vs NSGA-II+curr | 0.236 | 0.01114 | 6:24 | 0.001431 | 0.0003128 |
| Neuro-ES+curr vs NSGA-II | 0.386 | 1 | 11:19 | 0.2005 | 0.04491 |
| Neuro-ES+curr vs NSGA-II+coev+curr | 0.524 | 1 | 19:11 | 0.2005 | 0.7611 |
| Neuro-ES+curr vs NSGA-II+curr | 0.431 | 1 | 12:18 | 0.3616 | 0.102 |
| NSGA-II vs NSGA-II+coev+curr | 0.642 | 0.846 | 18:12 | 0.3616 | 0.08778 |
| NSGA-II vs NSGA-II+curr | 0.528 | 1 | 14:16 | 0.8555 | 0.6554 |
| NSGA-II+coev+curr vs NSGA-II+curr | 0.442 | 1 | 13:17 | 0.5847 | 0.1241 |

## Best champions compared on the same test configurations (paired sign test, McNemar-style)

| comparison | configs only first solves | only second solves | p |
|---|---|---|---|
| best GA vs best GA+coev+curr | 1638 | 2341 | 6.559e-29 |
| best GA vs best GA+curr | 1610 | 2384 | 1.315e-34 |
| best GA vs best MOEA/D | 1737 | 1880 | 0.01821 |
| best GA vs best MOEA/D+curr | 1879 | 2368 | 6.562e-14 |
| best GA vs best Neuro-ES+curr | 1378 | 2155 | 2.944e-39 |
| best GA vs best NSGA-II | 1404 | 2428 | 4.503e-62 |
| best GA vs best NSGA-II+coev+curr | 1630 | 2456 | 2.331e-38 |
| best GA vs best NSGA-II+curr | 1268 | 2377 | 2.138e-76 |
| best GA+coev+curr vs best GA+curr | 1468 | 1539 | 0.2018 |
| best GA+coev+curr vs best MOEA/D | 1978 | 1418 | 6.975e-22 |
| best GA+coev+curr vs best MOEA/D+curr | 1756 | 1542 | 0.0002071 |
| best GA+coev+curr vs best Neuro-ES+curr | 1577 | 1651 | 0.1988 |
| best GA+coev+curr vs best NSGA-II | 1348 | 1669 | 5.503e-09 |
| best GA+coev+curr vs best NSGA-II+coev+curr | 1278 | 1401 | 0.0184 |
| best GA+coev+curr vs best NSGA-II+curr | 1223 | 1629 | 3.047e-14 |
| best GA+curr vs best MOEA/D | 2157 | 1526 | 2.319e-25 |
| best GA+curr vs best MOEA/D+curr | 1776 | 1491 | 6.636e-07 |
| best GA+curr vs best Neuro-ES+curr | 1531 | 1534 | 0.9712 |
| best GA+curr vs best NSGA-II | 1345 | 1595 | 4.33e-06 |
| best GA+curr vs best NSGA-II+coev+curr | 1414 | 1466 | 0.3419 |
| best GA+curr vs best NSGA-II+curr | 1102 | 1437 | 3.182e-11 |
| best MOEA/D vs best MOEA/D+curr | 1738 | 2084 | 2.348e-08 |
| best MOEA/D vs best Neuro-ES+curr | 1275 | 1909 | 2.183e-29 |
| best MOEA/D vs best NSGA-II | 1262 | 2143 | 5.899e-52 |
| best MOEA/D vs best NSGA-II+coev+curr | 1477 | 2160 | 8.126e-30 |
| best MOEA/D vs best NSGA-II+curr | 1248 | 2214 | 3.128e-61 |
| best MOEA/D+curr vs best Neuro-ES+curr | 1520 | 1808 | 6.427e-07 |
| best MOEA/D+curr vs best NSGA-II | 1371 | 1906 | 8.855e-21 |
| best MOEA/D+curr vs best NSGA-II+coev+curr | 1424 | 1761 | 2.537e-09 |
| best MOEA/D+curr vs best NSGA-II+curr | 1392 | 2012 | 1.965e-26 |
| best Neuro-ES+curr vs best NSGA-II | 1321 | 1568 | 4.662e-06 |
| best Neuro-ES+curr vs best NSGA-II+coev+curr | 1577 | 1626 | 0.3964 |
| best Neuro-ES+curr vs best NSGA-II+curr | 1314 | 1646 | 1.128e-09 |
| best NSGA-II vs best NSGA-II+coev+curr | 1649 | 1451 | 0.0004012 |
| best NSGA-II vs best NSGA-II+curr | 1228 | 1313 | 0.09562 |
| best NSGA-II+coev+curr vs best NSGA-II+curr | 1288 | 1571 | 1.305e-07 |

## Figures

![accuracy](accuracy_boxplot.png)
![convergence](convergence.png)
![objective space](objective_space.png)
![space-time](space_time.png)