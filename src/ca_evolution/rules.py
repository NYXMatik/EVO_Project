"""
Rule tables: encoding, hexadecimal (de)serialization and hand-designed reference rules.

Hexadecimal convention (the one used by Mitchell, Crutchfield & Das): the outputs for the
neighbourhoods 0000000, 0000001, ..., 1111111 are written left to right as one big binary
number. Under this convention the GKL rule is ``005F005F005F005F005FFF5F005FFF5F``.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Rule = NDArray[np.uint8]


def rule_length(radius: int) -> int:
    """Number of entries of the lookup table of a radius-``radius`` rule."""
    return 2 ** (2 * radius + 1)


def neighbourhoods(radius: int) -> NDArray[np.uint8]:
    """
    All neighbourhoods in the lookup-table order.

    :return: Array of shape ``(rule_length, 2r + 1)``; column ``j`` is the cell at offset ``j - r``.
    """
    width = 2 * radius + 1
    indices = np.arange(rule_length(radius))
    shifts = np.arange(width - 1, -1, -1)
    return ((indices[:, None] >> shifts[None, :]) & 1).astype(np.uint8)


def rule_from_function(function: Callable[[NDArray[np.uint8]], int], radius: int) -> Rule:
    """Builds a lookup table from a function of a neighbourhood (indexed by offset + radius)."""
    return np.array([function(n) for n in neighbourhoods(radius)], dtype=np.uint8)


def to_hex(rule: Rule) -> str:
    """Serializes a rule (length divisible by 4) as a hexadecimal string."""
    bits = "".join(str(int(b)) for b in rule)
    return f"{int(bits, 2):0{len(rule) // 4}X}"


def from_hex(text: str) -> Rule:
    """Deserializes a rule written by :func:`to_hex`."""
    bits = bin(int(text, 16))[2:].zfill(len(text) * 4)
    return np.array([int(b) for b in bits], dtype=np.uint8)


def gkl(radius: int = 3) -> Rule:
    """
    The Gacs-Kurdyumov-Levin rule (hand-designed, 1978): a cell in state 0 takes the majority of
    itself and its neighbours at distances 1 and 3 to the left; a cell in state 1 does the same
    looking to the right.
    """
    if radius < 3:
        raise ValueError("GKL needs radius >= 3")

    def function(n: NDArray[np.uint8]) -> int:
        center = radius
        if n[center] == 0:
            votes = n[center] + n[center - 1] + n[center - 3]
        else:
            votes = n[center] + n[center + 1] + n[center + 3]
        return int(votes >= 2)

    return rule_from_function(function, radius)


def local_majority(radius: int = 3) -> Rule:
    """Each cell takes the majority of its whole neighbourhood (a naive, poor solution)."""
    return rule_from_function(lambda n: int(n.sum() > radius), radius)


def constant(value: int, radius: int = 3) -> Rule:
    """Every cell becomes ``value`` (classifies everything the same: about 50% accuracy)."""
    return np.full(rule_length(radius), value, dtype=np.uint8)


def reference_rules(radius: int = 3) -> dict[str, Rule]:
    """Hand-designed reference rules used as baselines."""
    rules = {
        "all zeros": constant(0, radius),
        "all ones": constant(1, radius),
        "local majority": local_majority(radius),
    }
    if radius >= 3:
        rules["GKL"] = gkl(radius)
    return rules
