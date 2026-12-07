"""Shared pieces of the evolutionary algorithms: operators, the training-data provider, results."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ca_evolution.task import Batch, DensityClassification, Evaluation

Population = NDArray[np.uint8]
"""A population of rules, shape ``(population_size, rule_length)``."""


def random_population(size: int, length: int, rng: np.random.Generator) -> Population:
    """
    Initial population as in Mitchell et al.: the density of ones in each rule table is drawn
    uniformly from [0, 1], then every bit is set with that probability. (Uniform bits would give
    tables with density ~1/2 only, which is a strong, unwanted bias.)
    """
    densities = rng.random((size, 1))
    return (rng.random((size, length)) < densities).astype(np.uint8)


def one_point_crossover(
    parent1: NDArray[np.uint8], parent2: NDArray[np.uint8], rng: np.random.Generator
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Cuts both parents at the same random point and swaps the tails."""
    point = int(rng.integers(1, parent1.shape[0]))
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2


def flip_mutation(rule: NDArray[np.uint8], n_flips: int, rng: np.random.Generator) -> NDArray[np.uint8]:
    """Flips exactly ``n_flips`` distinct, randomly chosen bits (Mitchell et al. used 2)."""
    mutated = rule.copy()
    positions = rng.choice(rule.shape[0], size=n_flips, replace=False)
    mutated[positions] ^= 1
    return mutated


@dataclass(frozen=True)
class VariationConfig:
    """Parameters of the variation operators, shared by all the algorithms."""

    crossover_rate: float = 1.0
    """Probability of applying the crossover (otherwise the children are copies of the parents)."""
    n_flips: int = 2
    """Number of bits flipped in every child."""

    def make_children(
        self, parent1: NDArray[np.uint8], parent2: NDArray[np.uint8], rng: np.random.Generator
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        if rng.random() < self.crossover_rate:
            child1, child2 = one_point_crossover(parent1, parent2, rng)
        else:
            child1, child2 = parent1.copy(), parent2.copy()
        return flip_mutation(child1, self.n_flips, rng), flip_mutation(child2, self.n_flips, rng)


class TrainingSchedule(ABC):
    """
    Decides on which configurations the rules are trained. A schedule may also adapt to the
    results (see :meth:`observe`), which is how coevolution is implemented; it can therefore be
    combined with any algorithm.
    """

    name: str

    @abstractmethod
    def sample(self, task: DensityClassification, n_states: int, progress: float, rng: np.random.Generator) -> Batch:
        """
        :param progress: Fraction of the evaluation budget already used, in [0, 1].
        """

    def observe(self, correct: NDArray[np.bool_], rng: np.random.Generator) -> None:  # noqa: B027
        """Receives the results on the last sampled batch, shape ``(n_rules, n_states)``. No-op by default."""


@dataclass(frozen=True)
class UniformDensity(TrainingSchedule):
    """Density uniform over [0, 1] for the whole run (Mitchell et al.)."""

    name: str = "uniform"

    def sample(self, task: DensityClassification, n_states: int, progress: float, rng: np.random.Generator) -> Batch:
        return task.sample_uniform_density(n_states, rng)


@dataclass(frozen=True)
class Curriculum(TrainingSchedule):
    """
    Increasingly hard training data: the density is uniform over ``[0.5 - w, 0.5 + w]``, where
    the half-width ``w`` shrinks linearly from ``start_half_width`` (easy, far from 1/2) to
    ``end_half_width`` (hard, close to 1/2) during the first ``ramp`` fraction of the budget.
    """

    start_half_width: float = 0.5
    end_half_width: float = 0.05
    ramp: float = 0.75
    name: str = "curriculum"

    def half_width(self, progress: float) -> float:
        t = min(1.0, progress / self.ramp) if self.ramp > 0 else 1.0
        return self.start_half_width + (self.end_half_width - self.start_half_width) * t

    def sample(self, task: DensityClassification, n_states: int, progress: float, rng: np.random.Generator) -> Batch:
        w = self.half_width(progress)
        return task.sample_density_range(n_states, rng, 0.5 - w, 0.5 + w)


MONITOR_SEED = 12345


@dataclass
class TrainingEnvironment:
    """
    Provides training configurations and counts the evaluation budget
    (one unit = running one rule on one training batch).

    It also keeps a small fixed set of unbiased (hard) configurations used only for monitoring
    the progress in a way comparable between the methods; monitoring is not counted in the budget.
    """

    task: DensityClassification
    batch_size: int
    budget: int
    """Maximal number of rule evaluations."""
    rng: np.random.Generator
    schedule: TrainingSchedule = field(default_factory=UniformDensity)
    monitor_size: int = 300
    log_every: int = 0
    """Print a progress line every this many generations (0 = silent)."""
    used: int = 0
    monitor: Batch = field(init=False)

    def __post_init__(self) -> None:
        self.monitor = self.task.sample_unbiased(self.monitor_size, np.random.default_rng(MONITOR_SEED))

    @property
    def progress(self) -> float:
        return self.used / self.budget

    def has_budget_for(self, n_rules: int) -> bool:
        return self.used + n_rules <= self.budget

    def evaluate(self, rules: Population, batch: Batch) -> Evaluation:
        """Evaluates the rules on the given training batch, charging the budget."""
        if not self.has_budget_for(rules.shape[0]):
            raise RuntimeError("evaluation budget exceeded")
        self.used += rules.shape[0]
        return self.task.evaluate(rules, batch)

    def evaluate_on_fresh_batch(self, rules: Population) -> Evaluation:
        """Evaluates all the rules on one newly sampled training batch (so they are comparable)."""
        batch = self.schedule.sample(self.task, self.batch_size, self.progress, self.rng)
        evaluation = self.evaluate(rules, batch)
        self.schedule.observe(evaluation.correct, self.rng)
        return evaluation

    def monitor_accuracy(self, rule: NDArray[np.uint8]) -> float:
        return float(self.task.evaluate(rule, self.monitor).accuracy[0])


@dataclass
class GenerationRecord:
    """Statistics of one generation, measured on that generation's training batch."""

    generation: int
    evaluations: int
    best_accuracy: float
    mean_accuracy: float
    best_class_accuracies: tuple[float, float]
    n_non_dominated: int
    monitor_accuracy: float
    """Accuracy of the generation's best rule on the fixed unbiased monitoring set (comparable across methods)."""


@dataclass
class RunResult:
    """What an algorithm returns: the final population and the history of the run."""

    algorithm: str
    final_population: Population
    history: list[GenerationRecord] = field(default_factory=list)


def record(
    generation: int,
    environment: TrainingEnvironment,
    rules: Population,
    evaluation: Evaluation,
    fitness: NDArray[np.float64] | None = None,
) -> GenerationRecord:
    """
    Statistics of one generation. The "best" rule is the one with the highest ``fitness``
    (by default: the training accuracy).
    """
    from ca_evolution.algorithms.pareto import non_dominated_mask

    accuracy = evaluation.accuracy
    best = int(np.argmax(accuracy if fitness is None else fitness))
    class_accuracies = evaluation.class_accuracies[best]
    monitor_accuracy = environment.monitor_accuracy(rules[best])
    if environment.log_every and generation % environment.log_every == 0:
        print(
            f"  generation {generation:5d}  evaluations {environment.used:8d}  "
            f"best train acc {accuracy[best]:.3f}  leader on monitor set {monitor_accuracy:.3f}",
            flush=True,
        )
    return GenerationRecord(
        generation=generation,
        evaluations=environment.used,
        best_accuracy=float(accuracy[best]),
        mean_accuracy=float(accuracy.mean()),
        best_class_accuracies=(float(class_accuracies[0]), float(class_accuracies[1])),
        n_non_dominated=int(non_dominated_mask(evaluation.errors).sum()),
        monitor_accuracy=monitor_accuracy,
    )
