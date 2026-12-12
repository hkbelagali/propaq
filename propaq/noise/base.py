"""Contracts for Python-visible noise models."""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import Protocol, TypeAlias


class NoiseModel(ABC):
    """Nominal base for noise models that a propagator accepts.

    The built-in models run in native code. They join this class by
    `NoiseModel.register`, so `isinstance` works for them without inheritance.
    The class has no abstract method on purpose. The supported noise hooks have
    three different signatures. A model can supply more than one hook, so this
    marker does not require one particular signature. The structural contracts
    `WeightDampingNoise`, `KeyDampingNoise` and `LayerDampingNoise` describe the
    hook families. `AbstractPropagator` reads them at run time.
    """


class WeightDampingNoise(Protocol):
    """A noise model that damps a term by a factor that depends on its weight only."""

    def damping_factor(self, term_weight: int, active_modes: int) -> float:
        """Return the factor for a term of weight `term_weight`.

        Args:
            term_weight: The weight of the term.
            active_modes: Reserved. Propagators pass 0.
        """
        ...


class KeyDampingNoise(Protocol):
    """A noise model that damps a term by a factor that depends on its basis key."""

    def damping_factor_term(
        self, basis_kind: int, words: Sequence[int], n_units: int, weight: int
    ) -> float:
        """Return the factor for the term with key `words`.

        Args:
            basis_kind: The propagator's basis kind. 0 is Pauli, 1 is Majorana,
                and 2 is a custom basis.
            words: The term key as little-endian 64-bit words.
            n_units: The number of units of the term.
            weight: The weight of the term.
        """
        ...


class LayerDampingNoise(Protocol):
    """A noise model that depends on the circuit position, like a native plugin."""

    @property
    def depends(self) -> int:
        """Bit mask of inputs read. Bit 0 selects the key and bit 1 selects the layer."""
        ...

    def factor_term(
        self,
        basis_kind: int,
        words: Sequence[int],
        n_units: int,
        weight: int,
        layer_index: int = 0,
        n_layers: int = 0,
    ) -> float:
        """Return the factor for one term at one layer."""
        ...


#: Every structural form of a noise model that `AbstractPropagator` accepts.
NoiseHooks: TypeAlias = WeightDampingNoise | KeyDampingNoise | LayerDampingNoise
