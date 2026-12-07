"""MOEA/D with the Tchebycheff decomposition, on the same two objectives as NSGA-II."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ca_evolution.algorithms.common import (
    RunResult,
    TrainingEnvironment,
    VariationConfig,
    random_population,
    record,
)


def tchebycheff(
    errors: NDArray[np.float64], weights: NDArray[np.float64], ideal: NDArray[np.float64], min_weight: float = 1e-6
) -> NDArray[np.float64]:
    """``max_k w_k * |f_k - z_k|`` for every row of ``errors`` (broadcast with ``weights``)."""
    return np.max(np.maximum(weights, min_weight) * np.abs(errors - ideal), axis=-1)


@dataclass(frozen=True)
class MOEAD:
    """
    One subproblem per individual, with evenly spread weight vectors (w, 1 - w).
    A generational variant, so that fitnesses stay comparable with fresh training batches:
    every generation each subproblem breeds one child from two random neighbours; then the
    current solutions and all the children are evaluated together on a fresh batch
    (2 * population_size evaluations), the ideal point is taken from this batch, and each child
    replaces at most ``max_replacements`` neighbouring solutions it improves on.
    """

    population_size: int = 100
    neighbourhood_size: int = 10
    max_replacements: int = 2
    variation: VariationConfig = field(default_factory=VariationConfig)
    name: str = "MOEA/D"

    def run(self, environment: TrainingEnvironment) -> RunResult:
        rng = environment.rng
        size = self.population_size
        steps = np.linspace(0.0, 1.0, size)
        weights = np.stack([steps, 1.0 - steps], axis=1)
        distances = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=-1)
        neighbours = np.argsort(distances, axis=1, kind="stable")[:, : self.neighbourhood_size]

        population = random_population(size, environment.task.rule_length, rng)
        result = RunResult(self.name, population)

        generation = 0
        while environment.has_budget_for(2 * size):
            children = []
            for i in range(size):
                a, b = rng.choice(neighbours[i], size=2, replace=False)
                children.append(self.variation.make_children(population[a], population[b], rng)[0])
            children_array = np.vstack(children)

            combined = np.vstack([population, children_array])
            evaluation = environment.evaluate_on_fresh_batch(combined)
            result.history.append(record(generation, environment, combined, evaluation))
            errors = evaluation.errors
            current_errors, child_errors = errors[:size].copy(), errors[size:]
            ideal = errors.min(axis=0)

            for i in rng.permutation(size):
                candidates = neighbours[i][rng.permutation(self.neighbourhood_size)]
                replaced = 0
                for j in candidates:
                    if replaced >= self.max_replacements:
                        break
                    if tchebycheff(child_errors[i], weights[j], ideal) <= tchebycheff(current_errors[j], weights[j], ideal):
                        population[j] = children_array[i]
                        current_errors[j] = child_errors[i]
                        replaced += 1

            result.final_population = population.copy()
            generation += 1

        return result
