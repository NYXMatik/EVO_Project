import numpy as np
import pytest

from ca_evolution.algorithms import ALGORITHMS, METHODS, NSGAII, Coevolution, Curriculum, TrainingEnvironment
from ca_evolution.algorithms.coevolution import shared_fitness
from ca_evolution.algorithms.common import flip_mutation, one_point_crossover, random_population
from ca_evolution.algorithms.moead import tchebycheff
from ca_evolution.algorithms.pareto import (
    crowding_distance,
    domination_matrix,
    hypervolume_2d,
    non_dominated_mask,
    non_dominated_sort,
)
from ca_evolution.task import DensityClassification


def test_domination_and_sorting() -> None:
    points = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.6, 0.6], [1.0, 1.0], [0.5, 0.5]])
    dominates = domination_matrix(points)
    assert dominates[2, 3] and not dominates[3, 2]
    assert not dominates[2, 5] and not dominates[5, 2]  # equal points do not dominate each other
    np.testing.assert_array_equal(non_dominated_mask(points), [1, 1, 1, 0, 0, 1])
    fronts = [sorted(f.tolist()) for f in non_dominated_sort(points)]
    assert fronts == [[0, 1, 2, 5], [3], [4]]


def test_crowding_distance() -> None:
    points = np.array([[0.0, 1.0], [0.25, 0.75], [0.5, 0.5], [1.0, 0.0]])
    distance = crowding_distance(points)
    assert np.isinf(distance[0]) and np.isinf(distance[3])
    np.testing.assert_allclose(distance[1:3], [1.0, 1.5])


def test_hypervolume() -> None:
    assert hypervolume_2d(np.array([[0.0, 0.0]])) == pytest.approx(1.0)
    assert hypervolume_2d(np.array([[0.5, 0.5]])) == pytest.approx(0.25)
    assert hypervolume_2d(np.array([[0.0, 0.5], [0.5, 0.0], [0.6, 0.6]])) == pytest.approx(0.75)
    assert hypervolume_2d(np.array([[1.0, 0.0], [0.0, 1.0]])) == pytest.approx(0.0)


def test_tchebycheff() -> None:
    value = tchebycheff(np.array([0.4, 0.2]), np.array([0.5, 0.5]), np.array([0.0, 0.0]))
    assert value == pytest.approx(0.2)


def test_operators() -> None:
    rng = np.random.default_rng(0)
    a, b = np.zeros(128, dtype=np.uint8), np.ones(128, dtype=np.uint8)
    c1, c2 = one_point_crossover(a, b, rng)
    assert c1.sum() + c2.sum() == 128
    assert c1[0] == 0 and c1[-1] == 1  # cut point in 1..127: head from a, tail from b
    assert flip_mutation(a, 2, rng).sum() == 2
    assert random_population(50, 128, rng).shape == (50, 128)


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_algorithms_respect_the_budget(name: str) -> None:
    task = DensityClassification(n_cells=31)
    environment = TrainingEnvironment(task, batch_size=20, budget=500, rng=np.random.default_rng(1))
    result = ALGORITHMS[name](population_size=20).run(environment)
    assert environment.used <= 500
    assert result.final_population.shape == (20, 128)
    assert result.history and result.history[-1].evaluations == environment.used


def test_curriculum_shrinks_towards_one_half() -> None:
    schedule = Curriculum(start_half_width=0.5, end_half_width=0.05, ramp=0.5)
    assert schedule.half_width(0.0) == pytest.approx(0.5)
    assert schedule.half_width(0.25) == pytest.approx(0.275)
    assert schedule.half_width(0.9) == pytest.approx(0.05)
    task = DensityClassification(n_cells=101)
    densities = schedule.sample(task, 500, 1.0, np.random.default_rng(0)).states.mean(axis=1)
    assert densities.min() >= 0.44 and densities.max() <= 0.56


def test_environment_uses_the_schedule_and_counts_budget() -> None:
    task = DensityClassification(n_cells=101)
    environment = TrainingEnvironment(task, 50, 1000, np.random.default_rng(1), schedule=Curriculum(ramp=0.0))
    environment.evaluate_on_fresh_batch(random_population(10, 128, np.random.default_rng(2)))
    assert environment.used == 10


def test_shared_fitness() -> None:
    correct = np.array([[True, True, False], [True, False, False]])
    rule_fitness, configuration_fitness = shared_fitness(correct)
    # config 0 solved by both rules (worth 1/2 each), config 1 only by rule 0 (worth 1)
    np.testing.assert_allclose(rule_fitness, [1.5, 0.5])
    # rule 0 fails only on config 2 (worth 1); rule 1 fails on configs 1 and 2 (worth 1/2 each)
    # config 2 is solved by nobody, so it earns nothing despite defeating both rules
    np.testing.assert_allclose(configuration_fitness, [0.0, 0.5, 0.0])


def test_methods_build_with_their_schedules() -> None:
    assert METHODS["ga_curriculum"].build(20).name == "GA+curr"
    assert METHODS["ga_coev_curriculum"].build(20).name == "GA+coev+curr"
    assert isinstance(METHODS["nsga2"].build(20), NSGAII)
    first, second = METHODS["ga_coev"].new_schedule(), METHODS["ga_coev"].new_schedule()
    assert first is not second  # stateful schedules must not be shared between runs


def test_coevolution_moves_configurations_towards_hard_ones() -> None:
    task = DensityClassification(n_cells=49)
    schedule = Coevolution()
    rng = np.random.default_rng(3)
    for _ in range(60):
        batch = schedule.sample(task, 40, 0.0, rng)
        # an idealized population of rules that solves exactly the configurations far from 1/2
        far = np.abs(batch.states.mean(axis=1) - 0.5) > 0.15
        correct = np.repeat(far[None, :], 10, axis=0)
        correct[0] = True  # one rule solves everything, so no configuration is unsolvable
        schedule.observe(correct, rng)
    assert schedule.densities is not None
    assert np.median(np.abs(schedule.densities - 0.5)) < 0.15


@pytest.mark.parametrize("name", ["ga", "nsga2", "moead"])
def test_algorithms_improve_on_random_rules(name: str) -> None:
    task = DensityClassification(n_cells=59)
    environment = TrainingEnvironment(task, batch_size=60, budget=10000, rng=np.random.default_rng(2))
    result = ALGORITHMS[name](population_size=50).run(environment)
    assert max(h.best_accuracy for h in result.history) > 0.7
