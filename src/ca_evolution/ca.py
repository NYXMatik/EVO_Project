"""
Fast simulation of one-dimensional, binary, periodic cellular automata.

A rule of radius ``r`` is a lookup table of ``2 ** (2r + 1)`` bits. The neighbourhood of a cell
``i`` is read from left (``i - r``) to right (``i + r``) as a binary number, the leftmost cell
being the most significant bit; the rule's output is the table entry at that index.
"""

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

UNDECIDED = -1
"""Classification of a final state which is not uniform (neither all zeros nor all ones)."""


@njit(cache=True)
def _step(state: NDArray[np.uint8], out: NDArray[np.uint8], rule: NDArray[np.uint8], radius: int) -> bool:
    """
    Computes one synchronous update of the whole (periodic) lattice.

    :return: True if at least one cell changed its state.
    """
    n = state.shape[0]
    mask = (1 << (2 * radius + 1)) - 1
    index = 0
    for offset in range(-radius, radius + 1):
        index = (index << 1) | state[(offset + n) % n]

    changed = False
    for i in range(n):
        value = rule[index]
        out[i] = value
        if value != state[i]:
            changed = True
        index = ((index << 1) & mask) | state[(i + radius + 1) % n]
    return changed


@njit(cache=True)
def _final_classification(rule: NDArray[np.uint8], initial: NDArray[np.uint8], steps: int, radius: int) -> int:
    """
    Runs the automaton for at most ``steps`` steps (stopping early at a fixed point)
    and classifies the final state: 0 (all zeros), 1 (all ones) or UNDECIDED.

    A uniform final state counts only if it is a *fixed point* (the rule maps the all-0
    neighbourhood to 0, resp. the all-1 neighbourhood to 1). Otherwise a rule could "answer" by
    blinking between all zeros and all ones and be right whenever the time limit hits the right
    phase; evolution does find this loophole.
    """
    current = initial.copy()
    following = np.empty_like(current)
    for _ in range(steps):
        if not _step(current, following, rule, radius):
            break
        current, following = following, current

    first = current[0]
    for i in range(1, current.shape[0]):
        if current[i] != first:
            return UNDECIDED
    if first == 0 and rule[0] != 0:
        return UNDECIDED
    if first == 1 and rule[rule.shape[0] - 1] != 1:
        return UNDECIDED
    return int(first)


@njit(parallel=True, cache=True)
def classify(
    rules: NDArray[np.uint8], initial_states: NDArray[np.uint8], steps: int, radius: int
) -> NDArray[np.int8]:
    """
    Runs every rule on every initial configuration.

    :param rules: Lookup tables, shape ``(n_rules, 2 ** (2r + 1))``.
    :param initial_states: Initial configurations, shape ``(n_states, n_cells)``.
    :param steps: The maximal number of time steps.
    :param radius: The radius of the neighbourhood.
    :return: Final classifications, shape ``(n_rules, n_states)``: 0, 1 or UNDECIDED (-1).
    """
    n_rules = rules.shape[0]
    n_states = initial_states.shape[0]
    result = np.empty((n_rules, n_states), dtype=np.int8)
    for task in prange(n_rules * n_states):
        rule_index = task // n_states
        state_index = task % n_states
        result[rule_index, state_index] = _final_classification(
            rules[rule_index], initial_states[state_index], steps, radius
        )
    return result


@njit(cache=True)
def _space_time(rule: NDArray[np.uint8], initial: NDArray[np.uint8], steps: int, radius: int) -> NDArray[np.uint8]:
    history = np.empty((steps + 1, initial.shape[0]), dtype=np.uint8)
    history[0] = initial
    for t in range(steps):
        _step(history[t], history[t + 1], rule, radius)
    return history


def space_time(rule: NDArray[np.uint8], initial: NDArray[np.uint8], steps: int, radius: int) -> NDArray[np.uint8]:
    """
    Returns the whole evolution of the automaton (a space-time diagram).

    :return: Array of shape ``(steps + 1, n_cells)``; row ``t`` is the state at time ``t``.
    """
    return _space_time(
        np.ascontiguousarray(rule, dtype=np.uint8),
        np.ascontiguousarray(initial, dtype=np.uint8),
        steps,
        radius,
    )
