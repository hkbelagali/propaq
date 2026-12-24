"""
Basis-independent circuits and rotation parameters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, cast

from propaq.basis import Basis

from ._utils import _validate_parameter_index


@dataclass(frozen=True)
class Parameter:
    """
    An angle that the user supplies at surrogate evaluation time.
    """

    index: int
    """
    The position of the angle in the parameter vector.
    """

    def __post_init__(self) -> None:
        _validate_parameter_index(self.index)


@dataclass(frozen=True)
class Rotation:
    """
    A basis generator and an angle, with the `conjugate` convention of the basis.
    """

    generator: Basis
    """
    The basis term that generates the rotation.
    """
    angle: float | Parameter
    """
    The rotation angle in radians, or a symbolic `Parameter`.
    """
    qiskit_gate_idx: int | None = None
    """
    The index of the originating Qiskit gate, or None for other circuits.
    """
    generator_phase: complex = 1
    """
    The complex factor of the generator.

    A value other than 1 needs a basis whose `conjugate` method accepts a phase. The
    constructor raises `ValueError` if the value is not finite.
    """

    def __post_init__(self) -> None:
        phase = complex(self.generator_phase)
        if not isfinite(phase.real) or not isfinite(phase.imag):
            raise ValueError("generator_phase must be finite")
        object.__setattr__(self, "generator_phase", phase)


class Circuit:
    """
    Rotations in circuit order, grouped into layers for noise application.
    """

    layers: list[list[Rotation]]
    """
    The layers of rotations. A layer holds the gates that can run in parallel.
    """

    parameter_sources: tuple[Any, ...]
    """
    The binding source of each angle slot. The framework constructors fill it.
    """

    qiskit_parameters: tuple[Any, ...]
    """
    The distinct framework parameters in first-seen order.
    """

    def __init__(self, rotations: Iterable[Rotation] | Iterable[Iterable[Rotation]]) -> None:
        """
        Construct layers from a flat or nested iterable of rotations.

        Args:
            rotations: Rotations, or layers of rotations, in circuit order.

        Raises:
            TypeError: If an element is not a `Rotation`.
        """
        items = list(rotations)
        if all(isinstance(r, Rotation) for r in items):
            self.layers = [[cast("Rotation", r)] for r in items]
        else:
            self.layers = [list(cast("Iterable[Rotation]", layer)) for layer in items]
        if any(not isinstance(r, Rotation) for layer in self.layers for r in layer):
            raise TypeError("a circuit contains Rotation objects or layers of Rotation objects")
        self.parameter_sources = ()
        self.qiskit_parameters = ()

    @property
    def n_params(self) -> int:
        """
        The number of angle slots that this circuit needs.
        """
        return max(
            (
                r.angle.index + 1
                for layer in self.layers
                for r in layer
                if isinstance(r.angle, Parameter)
            ),
            default=0,
        )

    def parameter_values(self, values: Mapping[Any, float] | Iterable[float]) -> list[float]:
        """
        Resolve framework bindings or an ordered sequence to angle slots.

        Args:
            values: A mapping from framework parameters to values, or an ordered
                sequence with one value for each angle slot.

        Returns:
            One value for each angle slot.

        Raises:
            ValueError: If a value is not finite or the values do not cover every slot.
            KeyError: If a mapping lacks a parameter.
        """
        if isinstance(values, Mapping):
            slots: Iterable[float] = (
                [
                    source.scale
                    if source.parameter is None
                    else source.scale * values[source.parameter]
                    for source in self.parameter_sources
                ]
                if self.parameter_sources
                else [values[i] for i in range(self.n_params)]
            )
        else:
            slots = values
        resolved = [float(value) for value in slots]
        if len(resolved) < self.n_params or not all(isfinite(value) for value in resolved):
            raise ValueError("parameter values must be finite and cover every angle slot")
        return resolved

    def bind(self, values: Mapping[Any, float] | Iterable[float]) -> Circuit:
        """
        Return a numerical circuit with values for its symbolic angles.

        Args:
            values: A mapping from framework parameters to values, or an ordered
                sequence with one value for each angle slot.

        Raises:
            ValueError: If a value is not finite or the values do not cover every slot.
            KeyError: If a mapping lacks a parameter.
        """
        resolved = self.parameter_values(values)
        return Circuit(
            [
                [
                    Rotation(
                        r.generator,
                        resolved[r.angle.index] if isinstance(r.angle, Parameter) else r.angle,
                        r.qiskit_gate_idx,
                        r.generator_phase,
                    )
                    for r in layer
                ]
                for layer in self.layers
            ]
        )

    @classmethod
    def from_qiskit(cls, source: Any, *, basis: type[Basis], symbolic: bool = False) -> Circuit:
        """
        Convert a Qiskit circuit to rotations in a basis.

        `Pauli` and `Majorana` have built-in conversions. Another basis must define a
        `lower_qiskit_gate` method.

        Args:
            source: A Qiskit `QuantumCircuit`.
            basis: The basis class of the generators.
            symbolic: Whether to keep affine parameter expressions as symbolic angles.

        Returns:
            The converted circuit.

        Raises:
            NotImplementedError: If the basis has no conversion for the framework.
        """
        return cls._from_framework(source, basis, "qiskit", symbolic)

    @classmethod
    def from_cirq(cls, source: Any, *, basis: type[Basis], symbolic: bool = False) -> Circuit:
        """
        Convert a Cirq circuit to rotations in a basis.

        `Pauli` and `Majorana` have built-in conversions. Another basis must define a
        `lower_cirq_gate` method.

        Args:
            source: A Cirq `Circuit`.
            basis: The basis class of the generators.
            symbolic: Whether to keep affine parameter expressions as symbolic angles.

        Returns:
            The converted circuit.

        Raises:
            NotImplementedError: If the basis has no conversion for the framework.
        """
        return cls._from_framework(source, basis, "cirq", symbolic)

    @classmethod
    def _from_framework(
        cls, source: Any, basis: type[Basis], framework: str, symbolic: bool
    ) -> Circuit:
        """
        Convert a circuit of the named framework.
        """
        from propaq.circuits.adapters.lowering import lower_framework

        return lower_framework(source, basis, framework, symbolic=symbolic)
