"""NSGA-II on two objectives: the error on majority-0 and the error on majority-1 configurations."""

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
from ca_evolution.algorithms.pareto import crowding_distance, non_dominated_sort


def _rank_and_crowding(errors: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    ranks = np.empty(errors.shape[0], dtype=np.intp)
    crowding = np.empty(errors.shape[0])
    for rank, front in enumerate(non_dominated_sort(errors)):
        ranks[front] = rank
        crowding[front] = crowding_distance(errors[front])
    return ranks, crowding


@dataclass(frozen=True)
class NSGAII:
    """
    Every generation, the parents and their children are evaluated together on a fresh
    training batch (2 * population_size evaluations), sorted into non-dominated fronts and
    truncated back to ``population_size`` using the crowding distance. Parents are chosen
    by binary tournaments (lower rank first, then larger crowding distance).
    """

    population_size: int = 100
    variation: VariationConfig = field(default_factory=VariationConfig)
    name: str = "NSGA-II"

    def run(self, environment: TrainingEnvironment) -> RunResult:
        rng = environment.rng
        size = self.population_size
        population = random_population(size, environment.task.rule_length, rng)
        ranks = np.zeros(size, dtype=np.intp)
        crowding = np.zeros(size)
        result = RunResult(self.name, population)

        generation = 0
        while environment.has_budget_for(2 * size):
            children = self._make_children(population, ranks, crowding, rng)
            combined = np.vstack([population, children])
            evaluation = environment.evaluate_on_fresh_batch(combined)
            result.history.append(record(generation, environment, combined, evaluation))

            survivors = self._select(evaluation.errors, size)
            population = combined[survivors]
            ranks, crowding = _rank_and_crowding(evaluation.errors[survivors])
            result.final_population = population
            generation += 1

        return result

    @staticmethod
    def _select(errors: NDArray[np.float64], size: int) -> NDArray[np.intp]:
        survivors: list[int] = []
        for front in non_dominated_sort(errors):
            free = size - len(survivors)
            if len(front) <= free:
                survivors.extend(front.tolist())
                continue
            order = np.argsort(-crowding_distance(errors[front]), kind="stable")
            survivors.extend(front[order[:free]].tolist())
            break
        return np.asarray(survivors, dtype=np.intp)

    def _make_children(
        self,
        population: Population,
        ranks: NDArray[np.intp],
        crowding: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> Population:
        def tournament() -> int:
            a, b = rng.choice(population.shape[0], size=2, replace=False)
            if ranks[a] != ranks[b]:
                return int(a if ranks[a] < ranks[b] else b)
            return int(a if crowding[a] >= crowding[b] else b)

        children = []
        while len(children) < population.shape[0]:
            children.extend(self.variation.make_children(population[tournament()], population[tournament()], rng))
        return np.vstack(children[: population.shape[0]])
