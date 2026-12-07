import numpy as np
import pytest

from ca_evolution.ca import UNDECIDED, classify, space_time
from ca_evolution.rules import constant, from_hex, gkl, local_majority, rule_length, to_hex
from ca_evolution.task import DensityClassification


def naive_step(state: np.ndarray, rule: np.ndarray, radius: int) -> np.ndarray:
    n = len(state)
    out = np.empty_like(state)
    for i in range(n):
        index = 0
        for offset in range(-radius, radius + 1):
            index = index * 2 + int(state[(i + offset) % n])
        out[i] = rule[index]
    return out


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_step_matches_naive_implementation(radius: int) -> None:
    rng = np.random.default_rng(0)
    rule = rng.integers(0, 2, rule_length(radius), dtype=np.uint8)
    state = rng.integers(0, 2, 31, dtype=np.uint8)
    history = space_time(rule, state, 10, radius)
    expected = state
    for t in range(1, 11):
        expected = naive_step(expected, rule, radius)
        np.testing.assert_array_equal(history[t], expected)


def test_elementary_rule_184_traffic() -> None:
    # Wolfram's rule 184 (radius 1): its table indexed by neighbourhood value is the binary expansion of 184
    rule = np.array([(184 >> i) & 1 for i in range(8)], dtype=np.uint8)
    state = np.array([1, 1, 0, 0, 0], dtype=np.uint8)
    np.testing.assert_array_equal(space_time(rule, state, 1, 1)[1], [1, 0, 1, 0, 0])


def test_gkl_matches_the_published_hex() -> None:
    assert to_hex(gkl()) == "005F005F005F005F005FFF5F005FFF5F"


def test_gkl_symmetries() -> None:
    from ca_evolution.explain import complement, distance_to_gkl, mirror

    rule = np.random.default_rng(7).integers(0, 2, 128, dtype=np.uint8)
    np.testing.assert_array_equal(mirror(mirror(rule)), rule)
    np.testing.assert_array_equal(complement(complement(rule)), rule)
    # GKL is invariant under swapping left/right together with 0/1 ("zeros look left, ones look right")
    np.testing.assert_array_equal(complement(mirror(gkl())), gkl())
    assert distance_to_gkl(mirror(gkl())) == 0


def test_hex_round_trip() -> None:
    rule = np.random.default_rng(1).integers(0, 2, 128, dtype=np.uint8)
    np.testing.assert_array_equal(from_hex(to_hex(rule)), rule)


def test_classify_constant_rules_and_undecided() -> None:
    task = DensityClassification(n_cells=21)
    states = np.random.default_rng(2).integers(0, 2, (5, 21), dtype=np.uint8)
    rules = np.stack([constant(0), constant(1)])
    outcomes = classify(rules, states, task.n_steps, task.radius)
    assert (outcomes[0] == 0).all() and (outcomes[1] == 1).all()

    identity = np.array([(i >> 3) & 1 for i in range(128)], dtype=np.uint8)  # copies the centre cell
    mixed = np.array([[0, 1] * 10 + [0]], dtype=np.uint8)
    assert classify(identity[None], mixed, 10, 3)[0, 0] == UNDECIDED


def test_blinking_uniform_state_is_not_an_answer() -> None:
    # "invert everything": all zeros <-> all ones forever; uniform at every step but never stable
    blinker = np.ones(128, dtype=np.uint8)
    blinker[127] = 0
    blinker[1:127] = 1 - (np.arange(1, 127) >> 3 & 1)
    states = np.zeros((1, 21), dtype=np.uint8)
    assert classify(blinker[None], states, 10, 3)[0, 0] == UNDECIDED
    assert classify(blinker[None], states, 11, 3)[0, 0] == UNDECIDED


def test_gkl_accuracy_is_close_to_the_literature() -> None:
    task = DensityClassification()
    batch = task.sample_unbiased(3000, np.random.default_rng(3))
    accuracy = task.evaluate(gkl(), batch).accuracy[0]
    assert 0.79 < accuracy < 0.85  # ~0.816 reported for N = 149


def test_local_majority_freezes_and_fails() -> None:
    task = DensityClassification()
    batch = task.sample_unbiased(500, np.random.default_rng(4))
    assert task.evaluate(local_majority(), batch).accuracy[0] < 0.1


def test_objectives_of_a_constant_rule() -> None:
    task = DensityClassification()
    batch = task.sample_uniform_density(400, np.random.default_rng(5))
    evaluation = task.evaluate(constant(0), batch)
    np.testing.assert_allclose(evaluation.class_accuracies[0], [1.0, 0.0])
    np.testing.assert_allclose(evaluation.errors[0], [0.0, 1.0])


def test_uniform_density_sampling_has_requested_counts() -> None:
    task = DensityClassification(n_cells=11)
    batch = task.sample_uniform_density(2000, np.random.default_rng(6))
    counts = batch.states.sum(axis=1)
    assert counts.min() == 0 and counts.max() == 11
    np.testing.assert_array_equal(batch.labels, counts > 5)
