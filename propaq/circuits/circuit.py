"""Basis-independent circuits and rotation parameters."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from propaq.basis import Basis


@dataclass(frozen=True)
class Parameter:
    """An angle supplied at surrogate evaluation time."""

    index: int

    def __post_init__(self):
        if not isinstance(self.index, int) or isinstance(self.index, bool) or self.index < 0:
            raise ValueError("a parameter index must be a nonnegative integer")


@dataclass(frozen=True)
class Rotation:
    """A basis generator and angle, using the basis's conjugate convention."""

    generator: Basis
    angle: float | Parameter
    qiskit_gate_idx: int | None = None
    generator_phase: complex = 1

    def __post_init__(self):
        phase = complex(self.generator_phase)
        if not isfinite(phase.real) or not isfinite(phase.imag):
            raise ValueError("generator_phase must be finite")
        object.__setattr__(self, "generator_phase", phase)


class Circuit:
    """Rotations in circuit order, grouped into layers for noise application."""

    def __init__(self, rotations):
        """Construct layers from a flat or nested iterable of rotations."""
        rotations = list(rotations)
        self.layers = (
            [[r] for r in rotations]
            if all(isinstance(r, Rotation) for r in rotations)
            else [list(layer) for layer in rotations]
        )
        if any(not isinstance(r, Rotation) for layer in self.layers for r in layer):
            raise TypeError("a circuit contains Rotation objects or layers of Rotation objects")
        self.parameter_sources = ()
        self.qiskit_parameters = ()

    @property
    def n_params(self):
        """Number of angle slots required by this circuit."""
        return max(
            (
                r.angle.index + 1
                for layer in self.layers
                for r in layer
                if isinstance(r.angle, Parameter)
            ),
            default=0,
        )

    def parameter_values(self, values):
        """Resolve framework bindings or an ordered sequence to angle slots."""
        if isinstance(values, Mapping):
            values = (
                [
                    source.scale
                    if source.parameter is None
                    else source.scale * values[source.parameter]
                    for source in self.parameter_sources
                ]
                if self.parameter_sources
                else [values[i] for i in range(self.n_params)]
            )
        values = [float(value) for value in values]
        if len(values) < self.n_params or not all(isfinite(value) for value in values):
            raise ValueError("parameter values must be finite and cover every angle slot")
        return values

    def bind(self, values):
        """Return a numerical circuit with its symbolic angles assigned."""
        values = self.parameter_values(values)
        return Circuit(
            [
                [
                    Rotation(
                        r.generator,
                        values[r.angle.index] if isinstance(r.angle, Parameter) else r.angle,
                        r.qiskit_gate_idx,
                        r.generator_phase,
                    )
                    for r in layer
                ]
                for layer in self.layers
            ]
        )

    @classmethod
    def from_qiskit(cls, source, *, basis, symbolic=False):
        """Lower a Qiskit circuit through the public Pauli or Majorana API."""
        return cls._from_framework(source, basis, source.num_qubits, "from_qiskit", symbolic)

    @classmethod
    def from_cirq(cls, source, *, basis, symbolic=False):
        """Lower a Cirq circuit through the public Pauli or Majorana API."""
        return cls._from_framework(source, basis, len(source.all_qubits()), "from_cirq", symbolic)

    @classmethod
    def _from_framework(cls, source, basis, n_units, method, symbolic):
        from propaq.circuits.adapters.lowering import lower_framework

        return lower_framework(source, basis, method.removeprefix("from_"), symbolic=symbolic)
