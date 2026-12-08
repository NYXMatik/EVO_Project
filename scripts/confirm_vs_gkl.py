"""Evaluate the best evolved rule and GKL once on 100 000 fresh unbiased configurations (paired sign test)."""
import numpy as np
from scipy import stats
from ca_evolution.ca import classify
from ca_evolution.rules import from_hex, gkl
from ca_evolution.task import DensityClassification
task = DensityClassification()
rules = np.stack([gkl(), from_hex("0001119D51151F17041DFFDF1D13FFD7")])
ok = []
for chunk in range(10):
    b = task.sample_unbiased(10000, np.random.default_rng(424242 + chunk))
    ok.append(classify(rules, b.states, task.n_steps, task.radius) == b.labels[None, :])
ok = np.concatenate(ok, axis=1)
a, g = ok[1], ok[0]
n1, n2 = int((a & ~g).sum()), int((g & ~a).sum())
print("GKL", g.mean(), "new", a.mean(), "only new", n1, "only GKL", n2, "p", stats.binomtest(n1, n1+n2, 0.5).pvalue)
