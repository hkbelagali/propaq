"""Nominal base of truncation operators."""

from abc import ABC


class Truncator(ABC):
    """Nominal base for composable truncation operators.

    The operators run in native code. They join this class by `Truncator.register`,
    so `isinstance` also works for the bare native objects that a propagator
    returns. The class has no abstract method on purpose. A Python subclass cannot
    add a new operator, because the propagation engines read only the native
    operator types.
    """
