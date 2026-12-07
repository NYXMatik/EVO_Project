"""
A neural representation of the rule, evolved by an evolution strategy.

The genotype is the weight vector of a small multilayer perceptron mapping a neighbourhood
(2r + 1 cells encoded as -1/+1) to a single output; the cell becomes 1 iff the output is positive.
To evaluate a genotype, the network is queried on all 2^(2r+1) neighbourhoods, which yields an
ordinary lookup table (the phenotype), simulated exactly like the evolved tables.

The difference from the bit-string representation is the *fitness landscape*: a small change
of a weight changes the outputs of many similar neighbourhoods at once, and the network has a
built-in bias toward "smooth" (similar-neighbourhood => similar-output) rules.

The ES is elitist like the Mitchell-style GA (the ``elite_size`` best survive), with a
self-adaptive, log-normally mutated step size per individual (as in the lab on evolution strategies).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ca_evolution.algorithms.common import RunResult, TrainingEnvironment, record
from ca_evolution.rules import neighbourhoods


@dataclass(frozen=True)
class NeuralRuleNetwork:
    """Layout of the weight vector of a ``(2r + 1) -> hidden (tanh) -> 1`` perceptron."""

    radius: int
    hidden: int

    @property
    def n_inputs(self) -> int:
        return 2 * self.radius + 1

    @property
    def n_parameters(self) -> int:
        return self.n_inputs * self.hidden + 2 * self.hidden + 1

    def tables(self, genomes: NDArray[np.float64]) -> NDArray[np.uint8]:
        """Decodes genomes of shape ``(n, n_parameters)`` into lookup tables ``(n, 2 ** (2r + 1))``."""
        n, h, i = genomes.shape[0], self.hidden, self.n_inputs
        inputs = neighbourhoods(self.radius).astype(np.float64) * 2.0 - 1.0
        w1 = genomes[:, : i * h].reshape(n, i, h)
        b1 = genomes[:, i * h : i * h + h]
        w2 = genomes[:, i * h + h : i * h + 2 * h]
        b2 = genomes[:, -1]
        hidden = np.tanh(np.einsum("li,nih->nlh", inputs, w1) + b1[:, None, :])
        output = np.einsum("nlh,nh->nl", hidden, w2) + b2[:, None]
        return (output > 0).astype(np.uint8)


@dataclass(frozen=True)
class NeuralES:
    population_size: int = 100
    elite_size: int | None = None
    """Number of survivors; by default 20% of the population."""
    hidden: int = 8
    initial_sigma: float = 0.3
    name: str = "Neuro-ES"

    def run(self, environment: TrainingEnvironment) -> RunResult:
        rng = environment.rng
        network = NeuralRuleNetwork(environment.task.radius, self.hidden)
        tau = 1.0 / np.sqrt(network.n_parameters)
        genomes = rng.normal(0.0, 1.0, (self.population_size, network.n_parameters))
        sigmas = np.full(self.population_size, self.initial_sigma)
        tables = network.tables(genomes)
        result = RunResult(self.name, tables)

        generation = 0
        while environment.has_budget_for(self.population_size):
            evaluation = environment.evaluate_on_fresh_batch(tables)
            result.history.append(record(generation, environment, tables, evaluation))
            order = np.argsort(-evaluation.accuracy, kind="stable")
            result.final_population = tables[order]

            elite_size = self.elite_size if self.elite_size is not None else max(2, round(0.2 * self.population_size))
            elite = order[:elite_size]
            parents = elite[rng.integers(0, elite_size, self.population_size - elite_size)]
            child_sigmas = sigmas[parents] * np.exp(tau * rng.normal(size=parents.shape[0]))
            children = genomes[parents] + child_sigmas[:, None] * rng.normal(size=(parents.shape[0], network.n_parameters))
            genomes = np.vstack([genomes[elite], children])
            sigmas = np.concatenate([sigmas[elite], child_sigmas])
            tables = network.tables(genomes)
            generation += 1

        return result
