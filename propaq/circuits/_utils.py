"""
Shared utilities for circuit classes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .abstract import AbstractRotation

_R = TypeVar("_R", bound="AbstractRotation")


def _validate_parameter_index(index: int) -> None:
    """
    Reject values that cannot identify a nonnegative symbolic angle slot.

    Raises:
        ValueError: If `index` is not a nonnegative integer.
    """
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("a parameter index must be a nonnegative integer")


def compound_gate_reversed(rotations: list[_R]) -> list[_R]:
    """
    Reverse the rotations of one layer for the inverse circuit.

    The function keeps the rotations of each compound gate together.

    Args:
        rotations: The rotations of one layer, in application order.

    Returns:
        The regrouped rotations with negated angles.
    """
    compound_gates: list[list[_R]] = []
    current: list[_R] = []
    for rot in rotations:
        current.append(rot)
        if not rot.is_intermediate:
            compound_gates.append(current)
            current = []
    if current:
        compound_gates.append(current)

    result: list[_R] = []
    for gate in reversed(compound_gates):
        reversed_gate = list(reversed(gate))
        for i, rot in enumerate(reversed_gate):
            result.append(type(rot)(rot.generator, -rot.angle, i < len(reversed_gate) - 1))
    return result
