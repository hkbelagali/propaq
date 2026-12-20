"""Pauli and Majorana interfaces over the compiled basis frontend."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING, Any, ClassVar

from propaq._rust_core import PropagationResult
from propaq.bases import Majorana, Pauli
from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.circuits.circuit import Circuit, Parameter, Rotation
from propaq.datatypes import MajoranaMonomial, MajoranaTermSum, PauliString, PauliTermSum
from propaq.propagators._backend import check_initial_state, from_backend, require_n_units
from propaq.propagators.generic import Propagator
from propaq.propagators.surrogate import SurrogatePropagator

if TYPE_CHECKING:
    from propaq.propagators.abstract import CircuitLike

    ObservableLike = Basis | Expansion | PauliTermSum | MajoranaTermSum


def _layers(circuit: Any) -> Any:
    layers = getattr(circuit, "layers", None)
    if layers is not None:
        return layers
    rotations = getattr(circuit, "rotations", circuit)
    values = list(rotations)
    return values if values and isinstance(values[0], list | tuple) else [[r] for r in values]


class _NamedBasis:
    """Shared conversion of legacy terms and circuits into a basis frontend."""

    basis: ClassVar[type[Basis]] = Pauli
    term_type: ClassVar[type] = PauliString
    term_sum_type: ClassVar[type] = PauliTermSum

    def _term(self, term):
        if type(term) is self.basis:
            return term
        if not isinstance(term, self.term_type):
            raise TypeError(f"expected {self.term_type.__name__} or {self.basis.__name__}")
        if self.basis is Majorana:
            if term.n_modes % 2:
                raise ValueError("Majorana propagation requires an even number of modes")
            return Majorana(int(term.modes), n_units=term.n_modes // 2)
        width = term.n_qubits
        bits = BitMask(int(term.x), n_bits=width).interleave(BitMask(int(term.z), n_bits=width))
        return Pauli(bits)

    def _observable(self, observable, circuit):
        if isinstance(observable, Expansion):
            return observable
        if isinstance(observable, Basis | self.term_type):
            return Expansion(self._term(observable))
        terms = {self._term(term): coefficient for term, coefficient in observable.items()}
        if terms:
            return Expansion(terms)
        size = getattr(circuit, "n_modes", 0)
        units = size // 2 if self.basis is Majorana else size
        if not units:
            generators = [gate.generator for layer in _layers(circuit) for gate in layer]
            units = self._term(generators[0]).n_units if generators else 1
        return Expansion(basis=self.basis, n_units=units)

    def _circuit(self, circuit, *, n_units):
        def generator(term):
            term = self._term(term)
            if term.n_units < n_units:
                term = self.basis(term.bits.value, n_units=n_units)
            return term

        return Circuit(
            [
                [
                    Rotation(
                        generator(gate.generator),
                        Parameter(gate.param_index)
                        if getattr(gate, "param_index", None) is not None
                        else gate.angle,
                        generator_phase=getattr(gate, "generator_phase", 1),
                        qiskit_gate_idx=getattr(gate, "qiskit_gate_idx", None),
                    )
                    for gate in layer
                ]
                for layer in _layers(circuit)
            ]
        )

    def _legacy_terms(self, expansion, dtype):
        values = {}
        for term, coefficient in expansion.items():
            if self.basis is Majorana:
                paired = not (term.bits[0::2] ^ term.bits[1::2]).any()
                key = MajoranaMonomial(
                    term.bits.value, 2 * term.n_units, is_number_preserving=paired
                )
            else:
                key = PauliString(term.x.value, term.z.value, term.n_units)
            values[key] = coefficient.real if coefficient.imag == 0 else coefficient
        return self.term_sum_type(values, dtype=dtype)


class _PolicyDelegate:
    """Expose the noise and truncation policy of a wrapped propagator."""

    _propagator: Propagator | SurrogatePropagator

    @property
    def noise(self) -> Any:
        """The configured public noise specification."""
        return self._propagator.noise

    @property
    def truncators(self) -> list[Any]:
        """The public truncator specifications."""
        return self._propagator.truncators

    def set_noise(self, noise: Any = None) -> None:
        """Replace the noise policy, retaining the other settings."""
        self._propagator.set_noise(noise)

    def set_truncation(self, truncation: Any = None) -> None:
        """Replace the truncation pipeline, retaining the other settings."""
        self._propagator.set_truncation(truncation)


class _NamedPropagator(_NamedBasis, _PolicyDelegate):
    """A `Propagator` fixed to one basis, accepting legacy terms and circuits."""

    _propagator: Propagator
    basis_kind: ClassVar[int]

    def __init__(self, noise: Any = None, truncation: Any = None, **options: Any) -> None:
        options.setdefault("clifford_frame", True)
        self._propagator = Propagator(
            basis=self.basis, noise=noise, truncation=truncation, **options
        )

    @property
    def backend(self) -> Any:
        """The compiled backend propagator."""
        return self._propagator.backend

    def _inputs(self, observable: Any, circuit: Any) -> tuple[Expansion, Any, Any]:
        expansion = self._observable(observable, circuit)
        return self._propagator._inputs(
            expansion,
            self._circuit(circuit, n_units=expansion.n_units),
            dtype=getattr(observable, "dtype", None),
        )

    def propagate(
        self,
        observable: ObservableLike,
        circuit: CircuitLike[Any],
        filename: str | PathLike[str] | None = None,
    ) -> Any:
        """Back-propagate the observable and return the evolved terms.

        Returns:
            An `Expansion` when `observable` is a basis term or an expansion.
            Otherwise a term sum of the legacy class that matches the input.

        Raises:
            TypeError: If a term does not belong to this propagator's basis.
            ValueError: If the inputs do not match in size.
        """
        expansion, terms, gates = self._inputs(observable, circuit)
        result = self.backend.propagate(terms, gates, filename=filename)
        evolved = from_backend(result, self.basis, require_n_units(expansion))
        if isinstance(observable, Basis | Expansion):
            return evolved
        return self._legacy_terms(evolved, getattr(observable, "dtype", None))

    def expectation_value(
        self,
        observable: ObservableLike,
        circuit: CircuitLike[Any],
        initial_state: int = 0,
        filename: str | PathLike[str] | None = None,
    ) -> PropagationResult:
        """Return a real expectation and backend propagation diagnostics.

        Raises:
            TypeError: If a term does not belong to this propagator's basis.
            ValueError: If the inputs do not match in size or `initial_state`
                does not fit in the system.
        """
        expansion, terms, gates = self._inputs(observable, circuit)
        check_initial_state(initial_state, require_n_units(expansion))
        result: PropagationResult = self.backend.expectation_value(
            terms, gates, initial_state=initial_state, filename=filename
        )
        return result


class PauliPropagator(_NamedPropagator):
    """Propagate Pauli terms through LLVM-compiled Python algebra."""

    basis_kind = 0


class MajoranaPropagator(_NamedPropagator):
    """Propagate Majorana terms through LLVM-compiled Python algebra."""

    basis = Majorana
    term_type = MajoranaMonomial
    term_sum_type = MajoranaTermSum
    basis_kind = 1


class _NamedSurrogate(_NamedBasis, _PolicyDelegate):
    """A `SurrogatePropagator` fixed to one basis, accepting legacy terms and circuits."""

    _propagator: SurrogatePropagator

    def __init__(
        self, truncation: Any = None, logger: Any = None, noise: Any = None, **options: Any
    ) -> None:
        self._propagator = SurrogatePropagator(
            basis=self.basis, truncation=truncation, logger=logger, noise=noise, **options
        )

    def build(
        self, observable: ObservableLike, circuit: CircuitLike[Any], initial_state: int = 0
    ) -> Any:
        """Build a surrogate model for the observable and circuit.

        Raises:
            TypeError: If a term does not belong to this propagator's basis.
            ValueError: If the inputs do not match in size or `initial_state`
                does not fit in the system.
        """
        expansion = self._observable(observable, circuit)
        return self._propagator.build(
            expansion,
            self._circuit(circuit, n_units=expansion.n_units),
            initial_state=initial_state,
        )

    def load(self, path: str | PathLike[str]) -> Any:
        """Load a surrogate model written by a previous build."""
        return self._propagator.load(path)


class PauliSurrogatePropagator(_NamedSurrogate):
    """Build Pauli surrogates through LLVM-compiled Python algebra."""


class MajoranaSurrogatePropagator(_NamedSurrogate):
    """Build Majorana surrogates through LLVM-compiled Python algebra."""

    basis = Majorana
    term_type = MajoranaMonomial
    term_sum_type = MajoranaTermSum
