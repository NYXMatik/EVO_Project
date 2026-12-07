"""
The compared methods are combinations of three independent building blocks:

* an **algorithm**: GA, NSGA-II, MOEA/D or the neural ES;
* a **training-data source**: uniform density, curriculum, coevolution, or coevolution whose
  anchor configurations follow the curriculum;
* optionally a second stage, **refinement** of the champion (see :mod:`ca_evolution.refine`).
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from ca_evolution.algorithms.coevolution import Coevolution
from ca_evolution.algorithms.common import (
    Curriculum,
    RunResult,
    TrainingEnvironment,
    TrainingSchedule,
    UniformDensity,
    VariationConfig,
)
from ca_evolution.algorithms.ga import GeneticAlgorithm
from ca_evolution.algorithms.moead import MOEAD
from ca_evolution.algorithms.neural import NeuralES
from ca_evolution.algorithms.nsga2 import NSGAII


class Algorithm(Protocol):
    name: str

    def run(self, environment: TrainingEnvironment) -> RunResult: ...


ALGORITHMS: dict[str, Callable[..., Algorithm]] = {
    "ga": GeneticAlgorithm,
    "nsga2": NSGAII,
    "moead": MOEAD,
    "neural": NeuralES,
}

SCHEDULES: dict[str, tuple[str, Callable[[], TrainingSchedule]]] = {
    "uniform": ("", UniformDensity),
    "curriculum": ("+curr", Curriculum),
    "coev": ("+coev", Coevolution),
    "coev_curriculum": ("+coev+curr", lambda: Coevolution(anchors=Curriculum())),
}
"""Training-data sources: (suffix of the method's display name, factory of a fresh, per-run instance)."""


@dataclass(frozen=True)
class Method:
    """An algorithm, the source of its training data and optionally the refinement stage."""

    algorithm: str
    schedule: str = "uniform"
    options: dict[str, Any] = field(default_factory=dict)
    """Extra keyword arguments of the algorithm."""
    refine_generations: int = 0
    """Generations of the refinement stage (0 = no refinement)."""

    def build(self, population_size: int) -> Algorithm:
        algorithm = ALGORITHMS[self.algorithm](population_size=population_size, **self.options)
        suffix = SCHEDULES[self.schedule][0] + ("+refine" if self.refine_generations else "")
        return replace(algorithm, name=algorithm.name + suffix) if suffix else algorithm

    def new_schedule(self) -> TrainingSchedule:
        return SCHEDULES[self.schedule][1]()


SHARED = {"shared": True}

METHODS: dict[str, Method] = {
    "ga": Method("ga"),
    "nsga2": Method("nsga2"),
    "moead": Method("moead"),
    "ga_curriculum": Method("ga", "curriculum"),
    "nsga2_curriculum": Method("nsga2", "curriculum"),
    "moead_curriculum": Method("moead", "curriculum"),
    "ga_coev": Method("ga", "coev", SHARED),
    "ga_coev_curriculum": Method("ga", "coev_curriculum", SHARED),
    "nsga2_coev": Method("nsga2", "coev"),
    "nsga2_coev_curriculum": Method("nsga2", "coev_curriculum"),
    "neural": Method("neural"),
    "neural_curriculum": Method("neural", "curriculum"),
    "neural_coev_curriculum": Method("neural", "coev_curriculum"),
}
"""Candidate methods; the final comparison uses a subset (see the README)."""

__all__ = [
    "ALGORITHMS",
    "METHODS",
    "MOEAD",
    "NSGAII",
    "SCHEDULES",
    "Coevolution",
    "Curriculum",
    "GeneticAlgorithm",
    "Method",
    "NeuralES",
    "RunResult",
    "TrainingEnvironment",
    "UniformDensity",
    "VariationConfig",
]
