# Why do the evolved rules beat (or not) GKL?

## Test set (10 000 unbiased configurations, N = 149)

| rule | accuracy | majority-0 | majority-1 | wrong uniform answer | undecided | distance to GKL | only this solves | only GKL solves | sign test p |
|---|---|---|---|---|---|---|---|---|---|
| GKL | 0.8124 | 0.814 | 0.811 | 0.187 | 0.000 | 0 | - | - | - |
| population refinement [nsga2_curr_refined] + refine [selection 0.818] | 0.8205 | 0.789 | 0.852 | 0.179 | 0.000 | 36 | 1000 | 919 | 0.0678 |
| population refinement [nsga2_refined] + refine [selection 0.812] | 0.8084 | 0.772 | 0.844 | 0.192 | 0.000 | 53 | 1026 | 1066 | 0.394 |
| NSGA-II+curr (seed 2) [selection 0.808] | 0.8067 | 0.853 | 0.761 | 0.193 | 0.000 | 33 | 955 | 1012 | 0.207 |
| NSGA-II+curr (seed 0) [selection 0.806] | 0.8066 | 0.821 | 0.793 | 0.192 | 0.002 | 39 | 1153 | 1211 | 0.241 |

*Sign test*: on the configurations where exactly one of the two rules is right, is the rule right more often than GKL? (two-sided binomial test, H0: 50/50). *Distance to GKL*: number of differing table entries (out of 128) to the closest of GKL, its mirror image, its 0/1 complement and both. *Selection*: the rules shown were picked among all candidates on an independent set of 10 000 unbiased configurations (seed 77), not on the test set, so their test accuracy is unbiased. With several rules compared to GKL, a p-value below 0.05 / (number of rules) is needed (Bonferroni).

## Where is the difference? (accuracy by initial density)

![by density](accuracy_by_density.png)

- GKL: mean accuracy for densities within 0.03 of 1/2: 0.695
- population refinement [nsga2_curr_refined] + refine [selection 0.818]: mean accuracy for densities within 0.03 of 1/2: 0.698
- population refinement [nsga2_refined] + refine [selection 0.812]: mean accuracy for densities within 0.03 of 1/2: 0.681
- NSGA-II+curr (seed 2) [selection 0.808]: mean accuracy for densities within 0.03 of 1/2: 0.685
- NSGA-II+curr (seed 0) [selection 0.806]: mean accuracy for densities within 0.03 of 1/2: 0.664

## Does the strategy scale to longer lattices? (1000 unbiased configurations, 2N steps)

| rule | N = 149 | N = 599 | N = 999 |
|---|---|---|---|
| GKL | 0.804 | 0.764 | 0.756 |
| population refinement [nsga2_curr_refined] + refine [selection 0.818] | 0.805 | 0.773 | 0.747 |
| population refinement [nsga2_refined] + refine [selection 0.812] | 0.800 | 0.740 | 0.726 |
| NSGA-II+curr (seed 2) [selection 0.808] | 0.809 | 0.771 | 0.757 |
| NSGA-II+curr (seed 0) [selection 0.806] | 0.800 | 0.775 | 0.748 |

## Space-time diagrams on the same hard configurations

![space-time](space_time_comparison.png)