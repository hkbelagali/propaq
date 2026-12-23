"""
Classification of a basis class by the kind of its native term layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from propaq.basis import Basis

BasisKind: TypeAlias = Literal["Pauli", "Majorana", "Custom"]


def basis_kind(basis: type[Basis]) -> BasisKind:
    """
    Return the kind name of `basis`.

    The result is `"Pauli"` for the `Pauli` basis, `"Majorana"` for the `Majorana` basis, and
    `"Custom"` for every other class. The test uses identity, so a subclass of `Pauli` is
    `"Custom"`. The module imports the built-in bases on first call to avoid an import cycle.

    Args:
        basis: The basis class to classify.

    Returns:
        One of `"Pauli"`, `"Majorana"` or `"Custom"`.
    """
    from propaq.bases import Majorana, Pauli

    if basis is Pauli:
        return "Pauli"
    if basis is Majorana:
        return "Majorana"
    return "Custom"
