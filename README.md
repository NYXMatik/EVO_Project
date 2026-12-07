# Evolving cellular automata for density classification

Evolutionary Algorithms course project (AGH, 2026/27), topic 8:
*"Various ways of evolving cellular automata – can this be framed as a multiobjective optimization problem?"*

We evolve the rule of a one-dimensional cellular automaton (CA) that has to solve the
**density classification task**, compare several evolutionary approaches (single-objective,
multiobjective, coevolution, curriculum learning, a neural representation) against each other
and against the best-known hand-designed rule, **GKL**.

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

## Results so far

Test accuracy on the common 10 000-configuration test set (GKL: **0.8124**).

Screening, 6 seeds per method, population 100, budget 20 000 (measured on 5 000 of the test configurations):

| method | median | best |
|---|---|---|
| GA | 0.661 | 0.683 |
| NSGA-II | 0.673 | 0.759 |
| MOEA/D | 0.645 | 0.653 |
| GA + curriculum | 0.657 | 0.664 |
| NSGA-II + curriculum | 0.688 | 0.750 |
| MOEA/D + curriculum | 0.643 | 0.662 |
| GA + coevolution | 0.655 | 0.728 |
| GA + coevolution + curriculum | 0.621 | 0.759 |
| NSGA-II + coevolution | 0.665 | 0.678 |
| NSGA-II + coevolution + curriculum | 0.655 | 0.668 |
| Neural ES + curriculum | 0.657 | 0.711 |
| Neural ES + coevolution + curriculum | 0.657 | 0.680 |

Observations:

- **NSGA-II is clearly better than the single-objective GA** at the same budget: the two objectives
  protect the population from collapsing into "always 0" / "always 1" rules. MOEA/D does not help.
- **GA + coevolution + curriculum** is high-risk, high-reward: half of its runs stay in the
  trivial trap (~0.5), but the others reach the best results of all.
- Coevolution and the multiobjective formulation do not add up: both fight the same problem
  (collapse into one class), so combining them gives nothing over each of them alone.
- The neural representation is stable (~0.66) but does not reach the top.

Larger runs and refinement:

| run | test accuracy |
|---|---|
| GA + coev + curr, population 1000, batch 500, budget 400 000 | 0.766 |
| (1 + λ) refinement of the best GA + coev + curr champion | 0.790 |
| population refinement started from the best champions | **0.807** |
| GKL (hand-designed) | **0.812** |

The best evolved rule so far, `030000003F35003F171F137D173FFFFF`, is 0.5 percentage points below
GKL. Compared with GKL it is slightly worse on configurations with density very close to 1/2 and it
generalises less well to larger rings. Longer runs (population 1000, budget 2 000 000) and the
multiobjective variants at the same large configuration are in progress; this section will be
updated with the final 30-seed comparison.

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
scripts/               # long-running experiment chains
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
