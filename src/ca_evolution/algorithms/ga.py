"""Single-objective genetic algorithm, following Mitchell, Crutchfield & Das (1994/1996)."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ca_evolution.algorithms.common import (
    Population,
    RunResult,
    TrainingEnvironment,
    VariationConfig,
    random_population,
    record,
)


def elitist_reproduction(
    population: Population,
    fitness: NDArray[np.float64],
    elite_size: int,
    variation: VariationConfig,
    rng: np.random.Generator,
) -> tuple[Population, Population]:
    """
    Mitchell-style reproduction: the ``elite_size`` fittest rules survive unchanged and the rest
    of the population is replaced by children of parents drawn uniformly at random (with
    replacement) from the elite.

    :return: The population sorted by fitness (best first) and the next population.
    """
    size = population.shape[0]
    ordered = population[np.argsort(-fitness, kind="stable")]
    elite = ordered[:elite_size]
    children: list[NDArray[np.uint8]] = []
    while len(children) < size - elite_size:
        first, second = rng.integers(0, elite_size, size=2)
        children.extend(variation.make_children(elite[first], elite[second], rng))
    return ordered, np.vstack([elite, *children[: size - elite_size]])


@dataclass(frozen=True)
class GeneticAlgorithm:
    """
    Every generation the whole population is evaluated on a fresh training batch (fitness =
    fraction of correctly classified configurations), then reproduced elitistically.
    """

    population_size: int = 100
    elite_size: int | None = None
    """Number of surviving rules; by default 20% of the population (20 of 100, as in Mitchell et al.)."""
    variation: VariationConfig = field(default_factory=VariationConfig)
    shared: bool = False
    """Use the resource-sharing fitness (see coevolution) instead of the plain accuracy."""
    name: str = "GA"

    def run(self, environment: TrainingEnvironment) -> RunResult:
        from ca_evolution.algorithms.coevolution import shared_fitness

        rng = environment.rng
        elite_size = self.elite_size if self.elite_size is not None else max(2, round(0.2 * self.population_size))
        population = random_population(self.population_size, environment.task.rule_length, rng)
        result = RunResult(self.name, population)

        generation = 0
        while environment.has_budget_for(self.population_size):
            evaluation = environment.evaluate_on_fresh_batch(population)
            fitness = shared_fitness(evaluation.correct)[0] if self.shared else evaluation.accuracy
            result.history.append(record(generation, environment, population, evaluation, fitness))
            result.final_population, population = elitist_reproduction(
                population, fitness, elite_size, self.variation, rng
            )
            generation += 1

        return result
