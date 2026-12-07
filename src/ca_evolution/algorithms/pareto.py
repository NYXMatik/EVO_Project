"""Pareto dominance utilities. All objectives are minimized."""

import numpy as np
from numpy.typing import NDArray


def domination_matrix(objectives: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Element ``[i, j]`` is True iff solution ``i`` dominates solution ``j``."""
    rows = objectives[:, None, :]
    columns = objectives[None, :, :]
    return np.all(rows <= columns, axis=-1) & np.any(rows < columns, axis=-1)


def non_dominated_mask(objectives: NDArray[np.float64]) -> NDArray[np.bool_]:
    """True for the solutions not dominated by any other one."""
    return ~domination_matrix(objectives).any(axis=0)


def non_dominated_sort(objectives: NDArray[np.float64]) -> list[NDArray[np.intp]]:
    """Splits the solutions into fronts: the first is non-dominated, the second is non-dominated after removing the first, etc."""
    dominates = domination_matrix(objectives)
    remaining = np.ones(objectives.shape[0], dtype=bool)
    fronts = []
    while remaining.any():
        dominated = dominates[remaining][:, remaining].any(axis=0)
        indices = np.flatnonzero(remaining)[~dominated]
        fronts.append(indices)
        remaining[indices] = False
    return fronts


def crowding_distance(objectives: NDArray[np.float64]) -> NDArray[np.float64]:
    """NSGA-II crowding distance within one front; the extreme solutions get infinity."""
    n, m = objectives.shape
    distance = np.zeros(n)
    if n <= 2:
        distance[:] = np.inf
        return distance
    for k in range(m):
        order = np.argsort(objectives[:, k], kind="stable")
        values = objectives[order, k]
        distance[order[0]] = distance[order[-1]] = np.inf
        span = values[-1] - values[0]
        if span > 0:
            distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def hypervolume_2d(objectives: NDArray[np.float64], reference: tuple[float, float] = (1.0, 1.0)) -> float:
    """Area dominated by the given points (2 minimized objectives) and bounded by the reference point."""
    points = objectives[np.all(objectives < np.asarray(reference), axis=1)]
    if points.shape[0] == 0:
        return 0.0
    points = points[non_dominated_mask(points)]
    points = np.unique(points, axis=0)
    points = points[np.argsort(points[:, 0])]
    volume = 0.0
    previous_y = reference[1]
    for x, y in points:
        volume += (reference[0] - x) * (previous_y - y)
        previous_y = y
    return float(volume)
