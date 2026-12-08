# Evolving cellular automata for density classification

Evolutionary Algorithms course project (AGH, 2026/27), topic 8:
*"Various ways of evolving cellular automata – can this be framed as a multiobjective optimization problem?"*

We evolve the rule of a one-dimensional cellular automaton (CA) that has to solve the
**density classification task**, compare several evolutionary approaches (single-objective,
multiobjective, coevolution, curriculum learning, a neural representation) against each other
and against the best-known hand-designed rule, **GKL**.

**Main result:** an evolved rule found by multiobjective NSGA-II with a curriculum, followed by
refinement, classifies 81.95% of fresh random configurations correctly vs 81.41% for GKL
(paired sign test on 100 000 configurations, p = 9.5·10⁻⁵).

## The problem in a nutshell

- **Cellular automaton.** A ring of `N = 149` cells, each 0 or 1. At every time step every cell
  looks at itself and its 3 neighbours on each side (radius `r = 3`, 7 cells in total) and picks
  its new state from a **rule**: a lookup table with one output bit for each of the
  `2^7 = 128` possible neighbourhoods. A rule is therefore a 128-bit string – this is the genome.
- **Density classification task.** Starting from a random configuration, after at most `2N`
  steps the whole ring must become all ones if the initial configuration had more ones than
  zeros, and all zeros otherwise. This is hard for a CA, because every cell sees only 7 cells
  but the answer depends on all 149. No rule solves it perfectly.
- **GKL** (Gács, Kurdyumov and Levin, 1978) is a hand-designed rule that classifies about
  **81–82%** of random configurations correctly. It is our reference: the goal is an
  *evolved* rule that beats it.
- **Why multiobjective?** The task has two natural, conflicting objectives: accuracy on
  configurations with a majority of zeros and accuracy on configurations with a majority of
  ones. The trivial rule "always answer 0" scores 100% on one objective and 0% on the other,
  and a single-objective GA often gets stuck near such rules with ~50% overall accuracy.
  Pareto-based algorithms keep both kinds of rules alive and may combine them.

The hex encoding of the rules follows Mitchell, Crutchfield and Das (the most significant bit
corresponds to the neighbourhood `1111111`); GKL is `005F005F005F005F005FFF5F005FFF5F`.

## Methods

Every method is a combination of independent building blocks:

| building block | options |
|---|---|
| **algorithm** | `ga` – elitist GA of Mitchell et al. (elite 20%, one-point crossover, 2-bit mutation) · `nsga2` – NSGA-II with the two objectives above · `moead` – MOEA/D (Tchebycheff decomposition, neighbourhood 10, at most 2 replacements) · `neural` – the rule table is produced by a small MLP (7 → 8 tanh → 1) evolved by a self-adaptive evolution strategy |
| **training data** | `uniform` – density of each training configuration uniform in [0, 1] (Mitchell et al.) · `curriculum` – density in [0.5 − w, 0.5 + w], with `w` shrinking from 0.5 (easy) to 0.05 (hard) during the first 75% of the budget · `coev` – coevolution of the training configurations (Juillé and Pollack): a population of configuration densities evolves to be hard for the current rules, with resource-sharing fitness for the rules; half of every batch are "anchor" configurations to prevent drift · `coev_curriculum` – coevolution whose anchors follow the curriculum |
| **refinement** (optional second stage) | noise-aware (1 + λ) search or a small population GA started from the best rules found, evaluated on large batches of hard (unbiased) configurations ([`refine.py`](src/ca_evolution/refine.py)) |

Available method names (see [`algorithms/__init__.py`](src/ca_evolution/algorithms/__init__.py)):
`ga`, `nsga2`, `moead`, `ga_curriculum`, `nsga2_curriculum`, `moead_curriculum`, `ga_coev`,
`ga_coev_curriculum`, `nsga2_coev`, `nsga2_coev_curriculum`, `neural`, `neural_curriculum`,
`neural_coev_curriculum`.

All rule-table algorithms share the same variation operators and the same initialisation
(the density of ones in each rule table is drawn from U[0, 1], as in Mitchell et al.).

## Fair comparison

- **Equal budget.** The budget is counted in rule evaluations: one unit = one rule run on one
  training batch. With the default budget of 20 000 and population 100, the GA (which evaluates
  100 rules per generation) gets 200 generations, while NSGA-II and MOEA/D (which evaluate parents
  and children) get 100.
- **Fresh training data every generation**; within a generation all compared individuals are
  evaluated on the same batch.
- **Champion selection on a validation set** (1000 unbiased random configurations: every cell is
  1 with probability 1/2), never on the test set.
- **One common test set** of 10 000 unbiased random configurations (seed 2026). These are the hard
  cases: their density is close to 1/2. On this set GKL scores **0.8124**.
- **Paired design.** For a given seed, all methods start from the same initial population and use
  the same validation set.
- **A correct answer must be a fixed point.** The final configuration counts as an answer only if
  it is uniform *and* stays unchanged under the rule (`rule[0] = 0` for all zeros, `rule[127] = 1`
  for all ones). Without this check, evolution exploits a loophole: rules that blink between all
  zeros and all ones and happen to be in the right phase at step `2N` get an inflated score.
  An earlier, apparent "win" over GKL disappeared after this fix.

## Statistical analysis ([`analysis.py`](src/ca_evolution/analysis.py))

- Kruskal–Wallis over all methods.
- Pairwise Mann–Whitney U with Holm correction and the Vargha–Delaney A12 effect size.
- Pairwise tests paired by seed: the sign test and the Wilcoxon signed-rank test.
- The best rules compared on the same 10 000 test configurations: a McNemar-style sign test on
  the configurations that only one of the two rules classifies correctly.
- Hypervolume of the final populations in the objective space (reference point (1, 1)).
- Fraction of runs that escaped the trivial-rule trap (champion accuracy > 0.55).

Figures: box plots of the champions with the GKL line, convergence curves, objective-space plots
(Pareto fronts), and space-time diagrams.

[`explain.py`](src/ca_evolution/explain.py) compares selected rules with GKL in detail:
accuracy per class, wrong uniform answers vs. undecided runs, Hamming distance to GKL (also to its
mirror and complement), the paired sign test, accuracy as a function of the initial density,
scaling to larger rings (`N` = 149, 599, 999) and side-by-side space-time diagrams.

## Results

All accuracies are measured on the same test set of 10 000 unbiased configurations (seed 2026),
on which **GKL scores 0.8124**. Results are reported in three tiers; numbers from different tiers
are never compared directly. Full tables: [`docs/results/`](docs/results).

### Tier 1: main comparison (9 methods × 30 paired seeds, population 100, budget 20 000)

| method | mean ± std | median | best | escaped the trap |
|---|---|---|---|---|
| GA | 0.632 ± 0.055 | 0.651 | 0.680 | 26/30 |
| GA + curriculum | 0.589 ± 0.082 | 0.638 | 0.758 | 17/30 |
| GA + coev + curriculum | 0.612 ± 0.089 | 0.635 | 0.751 | 21/30 |
| MOEA/D | 0.651 ± 0.014 | 0.650 | 0.695 | 30/30 |
| MOEA/D + curriculum | 0.646 ± 0.021 | 0.647 | 0.729 | 30/30 |
| Neuro-ES + curriculum | 0.666 ± 0.030 | 0.659 | 0.758 | 30/30 |
| NSGA-II | 0.684 ± 0.042 | 0.664 | 0.783 | 30/30 |
| NSGA-II + coev + curriculum | 0.668 ± 0.034 | 0.658 | 0.763 | 30/30 |
| **NSGA-II + curriculum** | **0.690 ± 0.053** | 0.658 | **0.791** | 30/30 |

Kruskal–Wallis: H = 65.2, p = 4.4·10⁻¹¹. Selected pairwise tests (paired by seed):

| comparison | wins | sign test p | Wilcoxon p | Mann–Whitney p (Holm) | A12 |
|---|---|---|---|---|---|
| NSGA-II vs GA | 24:6 | 0.0014 | 6.3·10⁻⁵ | 0.0014 | 0.81 |
| NSGA-II + curr vs GA + curr | 25:5 | 0.0003 | 3.3·10⁻⁵ | 0.004 | 0.79 |
| MOEA/D vs GA | 15:15 | 1 | 0.35 | 1 | 0.52 |
| NSGA-II + curr vs NSGA-II | 16:14 | 0.86 | 0.66 | 1 | 0.47 |
| GA vs GA + curr | 19:7 | 0.029 | 0.0046 | 0.90 | 0.64 |

![main comparison](docs/results/main/accuracy_boxplot.png)

### Tier 2: large configuration (population 1000, batch 500, budget 400 000, seeds 0–4 paired)

| method | per seed | mean ± std |
|---|---|---|
| GA + curriculum | 0.766, 0.693, 0.683, 0.701, 0.670 | 0.703 ± 0.037 |
| GA + coev + curriculum (Juillé & Pollack style) | 0.766, 0.800, 0.693, 0.802, 0.781 | 0.769 ± 0.045 |
| **NSGA-II + curriculum** | 0.807, 0.798, 0.807, 0.796, 0.795 | **0.801 ± 0.006** |

NSGA-II + curriculum vs GA + curriculum (a clean pair: only the number of objectives differs) wins
5:0 on paired seeds (sign test p = 0.0625, the smallest value possible with 5 seeds; Mann–Whitney
p = 0.024, A12 = 1.0). Against the coevolutionary GA it is not significantly better on average
(2:3), but it is far more reliable (std 0.006 vs 0.045).

### Tier 3: best evolved rule vs GKL

The five NSGA-II + curriculum champions from Tier 2 were refined by a small population GA on large
batches of hard configurations ([`refine.py`](src/ca_evolution/refine.py)). Among all candidates,
rules were ranked on an independent selection set (seed 77), never on the test set.

| rule | test accuracy | only this solves | only GKL solves | sign test p |
|---|---|---|---|---|
| GKL `005F005F005F005F005FFF5F005FFF5F` | 0.8124 | – | – | – |
| **NSGA-II + curr + refinement** `0001119D51151F17041DFFDF1D13FFD7` | **0.8205** | 1000 | 919 | 0.068 |
| NSGA-II + curr, seed 2 (no refinement) | 0.8067 | 955 | 1012 | 0.21 |

Because the test-set difference was not significant, the winning rule was then evaluated **once**
on 100 000 new configurations that had never been used
([`scripts/confirm_vs_gkl.py`](scripts/confirm_vs_gkl.py)):

| rule | accuracy on 100 000 fresh configurations |
|---|---|
| GKL | 0.8141 |
| **evolved rule** | **0.8195** |

Paired sign test: the evolved rule alone is right on 9 766 configurations, GKL alone on 9 227,
**p = 9.5·10⁻⁵**. On longer rings it behaves like GKL (N = 599: 0.773 vs 0.764; N = 999: 0.747 vs
0.756, 1 000 configurations each). Details, accuracy by density and space-time diagrams:
[`docs/results/explain/explain.md`](docs/results/explain/explain.md).

![accuracy by density](docs/results/explain/accuracy_by_density.png)

### Answers to the research questions

1. **Can evolution get close to GKL?** Yes. The best evolved rule (multiobjective NSGA-II with
   curriculum, then refinement) is slightly but significantly better than GKL
   (0.8195 vs 0.8141 on 100 000 fresh configurations, p < 10⁻⁴). The gain is small (0.5 pp);
   the published best rules (~0.86) used far more computation.
2. **Is the multiobjective formulation better than a single objective?** Yes, with NSGA-II. It beats
   the GA at both budgets (Tier 1: p = 0.0014; Tier 2: 5/5 seeds), and every NSGA-II and MOEA/D run
   escapes the trivial "always 0 / always 1" trap (150/150), while 13–43% of GA runs stay in it.
   MOEA/D is not better than the GA: how the objectives are used matters, not only their number.
3. **Do the components add up?** Only partly. At the small budget, curriculum and coevolution do not
   improve NSGA-II and make the GA less reliable. At the large budget, curriculum + NSGA-II gives the
   best and most stable results, and coevolution helps the GA (0.769 vs 0.703), but combining
   coevolution with NSGA-II adds nothing: both fight the same collapse into one class.

Results are exactly reproducible: rerunning a seed gives the identical rule and accuracy.

## Running

Python ≥ 3.12 with `numpy`, `numba`, `scipy`, `matplotlib` (and `pytest` for the tests).

```bash
pip install -e .            # or: uv sync
python -m pytest            # tests (incl. GKL: hex code and ~81.6% accuracy as in the literature)

# comparison experiment: chosen methods x 30 seeds
python -m ca_evolution.experiment --methods ga nsga2 moead ga_coev_curriculum --runs 30 --out results/main
# statistics and figures: results/main/summary.md + PNG files
python -m ca_evolution.analysis results/main

# refinement of the best champions found (population mode), then a detailed comparison with GKL
python -m ca_evolution.refine results/main --mode population --top 10 --generations 2000 --out results/refined
python -m ca_evolution.explain results/refined results/main --top 3 --out results/explain
```

Without installing, set `PYTHONPATH=src`. The experiment can be interrupted and resumed: finished
runs are skipped. See `--help` of each module for all options (`--population`, `--budget`,
`--batch-size`, `--n-cells`, `--radius`, ...). [`scripts/`](scripts) contains the long runs
(large-scale coevolution, multiobjective variants at the same configuration).

The simulation is compiled with numba and runs in parallel; a run stops early once the
configuration reaches a fixed point.

## Project structure

```
src/ca_evolution/
├── ca.py              # CA simulation (numba, parallel, early stop at a fixed point)
├── rules.py           # rule encoding, hex codes, GKL and other reference rules
├── task.py            # density classification: sampling configurations, evaluation, objectives
├── algorithms/
│   ├── common.py      # operators, initialisation, training schedules (uniform, curriculum), budget
│   ├── pareto.py      # dominance, non-dominated sorting, crowding distance, hypervolume
│   ├── ga.py          # single-objective GA
│   ├── nsga2.py       # NSGA-II
│   ├── moead.py       # MOEA/D
│   ├── coevolution.py # coevolving training configurations
│   └── neural.py      # MLP rule representation + evolution strategy
├── experiment.py      # runs the experiment, saves JSON + NPZ per run
├── refine.py          # second-stage refinement of the champions
├── analysis.py        # statistical tests and figures
└── explain.py         # detailed comparison of selected rules with GKL
scripts/               # long-running experiment chains, confirmation run vs GKL
docs/results/          # final summaries and figures (tiers 1-3)
tests/                 # pytest
```

## References

- M. Mitchell, J. P. Crutchfield, R. Das, *Evolving cellular automata with genetic algorithms:
  a review of recent work*, 1996.
- P. Gács, G. L. Kurdyumov, L. A. Levin, *One-dimensional uniform arrays that wash out finite
  islands*, 1978.
- H. Juillé, J. B. Pollack, *Coevolving the "ideal" trainer: application to the discovery of
  cellular automata rules*, 1998.
- K. Deb et al., *A fast and elitist multiobjective genetic algorithm: NSGA-II*, 2002.
- Q. Zhang, H. Li, *MOEA/D: A multiobjective evolutionary algorithm based on decomposition*, 2007.
