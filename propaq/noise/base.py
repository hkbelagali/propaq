"""
Hook protocols for noise models that Python defines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypeAlias

from propaq._policy_base import NoiseModel as NoiseModel


class WeightDampingNoise(Protocol):
    """
    A noise model whose factor depends only on the term weight.
    """

    def damping_factor(self, term_weight: int, active_modes: int) -> float:
        """
        Return the factor for a term weight.

        Args:
            term_weight: The weight of the term.
            active_modes: A reserved argument. Propagators pass 0.
        """
        ...


class KeyDampingNoise(Protocol):
    """
    A noise model whose factor depends on the term key.
    """

    def damping_factor_term(
        self, basis_kind: int, words: Sequence[int], n_units: int, weight: int
    ) -> float:
        """
        Return the factor for one term.

        Args:
            basis_kind: The basis kind of the propagator. 0 is Pauli, 1 is Majorana,
                and 2 is a custom basis.
            words: The term key as little-endian 64-bit words.
            n_units: The number of units of the term.
            weight: The weight of the term.
        """
        ...


class LayerDampingNoise(Protocol):
    """
    A noise model whose factor can depend on the circuit layer.
    """

    @property
    def depends(self) -> int:
        """
        A bit mask of the inputs. Bit 0 selects the key and bit 1 selects the layer.
        """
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
        """
        Return the factor for one term at one layer.

        Args:
            basis_kind: The basis kind of the propagator. 0 is Pauli, 1 is Majorana,
                and 2 is a custom basis.
            words: The term key as little-endian 64-bit words.
            n_units: The number of units of the term.
            weight: The weight of the term.
            layer_index: The index of the layer, starting from zero.
            n_layers: The total number of layers.
        """
        ...


#: Every structural form of a noise model that `AbstractPropagator` accepts.
NoiseHooks: TypeAlias = WeightDampingNoise | KeyDampingNoise | LayerDampingNoise
