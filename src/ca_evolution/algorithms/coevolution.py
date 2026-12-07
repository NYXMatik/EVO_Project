"""
Coevolution of the training configurations with the rules,
inspired by Juillé & Pollack (1998), "Coevolving the 'ideal' trainer".

Implemented as a training-data source (a :class:`TrainingSchedule`), so it can be combined with
any algorithm. Each training batch consists of two parts:

* **evolved configurations**: a population of densities that evolves against the rules; every
  generation a fresh random configuration with each density is drawn, so that the rules cannot
  memorize particular bit patterns;
* **anchor configurations**: freshly drawn from another schedule (uniform density, or a
  curriculum). Without them the evolved configurations become hard before the rules learn
  anything, and the rules never escape the ~50% trivial strategies.

Fitness of a configuration (resource sharing): for every rule failing on it, ``1 / (number of
configurations that rule fails on)``; defeating a rule that is rarely defeated is worth a lot.
A configuration solved by no rule at all earns nothing (it is too hard to teach anything).
The evolved configurations therefore follow the rules toward the density 1/2: an automatic
curriculum ("arms race").

For the rules, :func:`shared_fitness` also offers the matching resource-sharing fitness (a rule
earns ``1 / (number of rules solving it)`` for every configuration it solves), used by the GA
in the coevolutionary methods.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ca_evolution.algorithms.common import TrainingSchedule, UniformDensity
from ca_evolution.task import Batch, DensityClassification


def shared_fitness(correct: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    :param correct: Whether rule ``i`` solves configuration ``j``, shape ``(n_rules, n_configurations)``.
    :return: Shared fitness of the rules and of the configurations.
    """
    solved = correct.astype(np.float64)
    failed = 1.0 - solved
    solvers_per_configuration = solved.sum(axis=0)
    failures_per_rule = failed.sum(axis=1)
    rule_fitness = (solved / np.maximum(solvers_per_configuration, 1.0)[None, :]).sum(axis=1)
    configuration_fitness = (failed / np.maximum(failures_per_rule, 1.0)[:, None]).sum(axis=0)
    configuration_fitness[solvers_per_configuration == 0] = 0.0
    return rule_fitness, configuration_fitness


@dataclass
class Coevolution(TrainingSchedule):
    anchors: TrainingSchedule = field(default_factory=UniformDensity)
    """Where the anchor configurations come from."""
    anchor_fraction: float = 0.5
    survival: float = 0.6
    """Fraction of the evolved configurations (the fittest) kept every generation."""
    density_sigma: float = 0.05
    """Standard deviation of the Gaussian mutation of a configuration's density."""
    name: str = "coevolution"
    densities: NDArray[np.float64] | None = None

    def sample(self, task: DensityClassification, n_states: int, progress: float, rng: np.random.Generator) -> Batch:
        n_evolved = n_states - int(round(self.anchor_fraction * n_states))
        if self.densities is None:
            self.densities = rng.random(n_evolved)
        evolved = task.sample_with_densities(self.densities, rng)
        anchors = self.anchors.sample(task, n_states - n_evolved, progress, rng)
        return Batch(np.vstack([evolved.states, anchors.states]), np.concatenate([evolved.labels, anchors.labels]))

    def observe(self, correct: NDArray[np.bool_], rng: np.random.Generator) -> None:
        assert self.densities is not None
        n = self.densities.shape[0]
        _, fitness = shared_fitness(correct)
        n_survivors = max(1, int(round(self.survival * n)))
        survivors = self.densities[np.argsort(-fitness[:n], kind="stable")[:n_survivors]]
        parents = survivors[rng.integers(0, n_survivors, size=n - n_survivors)]
        children = np.clip(parents + rng.normal(0.0, self.density_sigma, size=parents.shape[0]), 0.0, 1.0)
        self.densities = np.concatenate([survivors, children])
