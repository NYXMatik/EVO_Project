"""
The density classification task.

Given an initial configuration of an odd number of cells, the automaton should reach the
all-ones state if ones were the majority, and the all-zeros state otherwise, within ``steps``
time steps (by default ``2 * n_cells``, as in Mitchell et al.).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ca_evolution.ca import classify
from ca_evolution.rules import rule_length


@dataclass(frozen=True)
class Batch:
    """A set of initial configurations together with their correct answers."""

    states: NDArray[np.uint8]
    """Initial configurations, shape ``(n_states, n_cells)``."""
    labels: NDArray[np.uint8]
    """Majority value of each configuration, shape ``(n_states,)``."""

    def __len__(self) -> int:
        return self.states.shape[0]


@dataclass(frozen=True)
class Evaluation:
    """Results of running a set of rules on a batch."""

    correct: NDArray[np.bool_]
    """Whether each rule classified each configuration correctly, shape ``(n_rules, n_states)``."""
    labels: NDArray[np.uint8]

    @property
    def accuracy(self) -> NDArray[np.float64]:
        """Fraction of correctly classified configurations, per rule."""
        return self.correct.mean(axis=1)

    @property
    def class_accuracies(self) -> NDArray[np.float64]:
        """
        Accuracy on the majority-0 and on the majority-1 configurations separately,
        shape ``(n_rules, 2)``. These are the two (conflicting) objectives.
        """
        columns = []
        for label in (0, 1):
            mask = self.labels == label
            if not mask.any():
                columns.append(np.full(self.correct.shape[0], 0.5))
            else:
                columns.append(self.correct[:, mask].mean(axis=1))
        return np.stack(columns, axis=1)

    @property
    def errors(self) -> NDArray[np.float64]:
        """The two objectives as errors to be minimized: ``1 - class_accuracies``."""
        return 1.0 - self.class_accuracies


@dataclass(frozen=True)
class DensityClassification:
    """The density classification task for radius-``radius`` rules on ``n_cells`` cells."""

    n_cells: int = 149
    radius: int = 3
    steps: int | None = None
    """Maximal number of time steps; defaults to ``2 * n_cells``."""

    def __post_init__(self) -> None:
        if self.n_cells % 2 == 0:
            raise ValueError("n_cells must be odd, so that there is always a strict majority")

    @property
    def n_steps(self) -> int:
        return self.steps if self.steps is not None else 2 * self.n_cells

    @property
    def rule_length(self) -> int:
        return rule_length(self.radius)

    def _batch(self, states: NDArray[np.uint8]) -> Batch:
        labels = (states.sum(axis=1) * 2 > self.n_cells).astype(np.uint8)
        return Batch(states, labels)

    def _with_counts(self, n_ones: NDArray[np.int64], rng: np.random.Generator) -> Batch:
        """Random configurations with exactly ``n_ones[i]`` ones in the ``i``-th one."""
        keys = rng.random((n_ones.shape[0], self.n_cells))
        ranks = keys.argsort(axis=1).argsort(axis=1)
        return self._batch((ranks < n_ones[:, None]).astype(np.uint8))

    def sample_uniform_density(self, n_states: int, rng: np.random.Generator) -> Batch:
        """
        Configurations whose number of ones is uniform over ``0..n_cells`` (the training
        distribution of Mitchell et al.). Most of them are easy: far from the 50% density.
        """
        return self.sample_density_range(n_states, rng, 0.0, 1.0)

    def sample_density_range(self, n_states: int, rng: np.random.Generator, low: float, high: float) -> Batch:
        """Configurations whose density (fraction of ones) is uniform over ``[low, high]``."""
        lowest = int(np.ceil(low * self.n_cells))
        highest = max(lowest, int(np.floor(high * self.n_cells)))
        n_ones = rng.integers(lowest, highest, size=n_states, endpoint=True)
        return self._with_counts(n_ones, rng)

    def sample_with_densities(self, densities: NDArray[np.float64], rng: np.random.Generator) -> Batch:
        """One random configuration per requested density (rounded to a whole number of ones)."""
        n_ones = np.rint(np.clip(densities, 0.0, 1.0) * self.n_cells).astype(np.int64)
        return self._with_counts(n_ones, rng)

    def sample_unbiased(self, n_states: int, rng: np.random.Generator) -> Batch:
        """
        Configurations with every cell independently 0 or 1 with probability 1/2 (the standard
        test distribution). Their density is concentrated near 1/2, so they are hard.
        """
        states = (rng.random((n_states, self.n_cells)) < 0.5).astype(np.uint8)
        return self._batch(states)

    def evaluate(self, rules: NDArray[np.uint8], batch: Batch) -> Evaluation:
        """Runs every rule on every configuration of the batch."""
        rules = np.ascontiguousarray(np.atleast_2d(rules), dtype=np.uint8)
        if rules.shape[1] != self.rule_length:
            raise ValueError(f"expected rules of length {self.rule_length}, got {rules.shape[1]}")
        outcomes = classify(rules, np.ascontiguousarray(batch.states), self.n_steps, self.radius)
        correct = outcomes == batch.labels[None, :].astype(np.int8)
        return Evaluation(correct, batch.labels)
