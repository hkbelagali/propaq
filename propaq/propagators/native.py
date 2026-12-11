"""Pauli and Majorana interfaces over the compiled basis frontend."""

from propaq.bases import Majorana, Pauli
from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.circuits.circuit import Circuit, Parameter, Rotation
from propaq.datatypes import MajoranaMonomial, MajoranaTermSum, PauliString, PauliTermSum
from propaq.propagators.generic import Propagator
from propaq.propagators.surrogate import SurrogatePropagator


def _layers(circuit):
    layers = getattr(circuit, "layers", None)
    if layers is not None:
        return layers
    rotations = getattr(circuit, "rotations", circuit)
    values = list(rotations)
    return values if values and isinstance(values[0], list | tuple) else [[r] for r in values]


class _NamedBasis:
    basis: type[Basis] = Pauli
    term_type: type = PauliString
    term_sum_type: type = PauliTermSum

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


class _NamedPropagator(_NamedBasis):
    def __init__(self, noise=None, truncation=None, **options):
        options.setdefault("clifford_frame", True)
        self._propagator = Propagator(
            basis=self.basis, noise=noise, truncation=truncation, **options
        )

    @property
    def backend(self):
        return self._propagator.backend

    @property
    def noise(self):
        return self._propagator.noise

    @property
    def truncators(self):
        return self._propagator.truncators

    def set_noise(self, noise=None):
        self._propagator.set_noise(noise)

    def set_truncation(self, truncation=None):
        self._propagator.set_truncation(truncation)

    def _inputs(self, observable, circuit):
        expansion = self._observable(observable, circuit)
        return self._propagator._inputs(
            expansion,
            self._circuit(circuit, n_units=expansion.n_units),
            dtype=getattr(observable, "dtype", None),
        )

    def propagate(self, observable, circuit, filename=None):
        expansion, terms, gates = self._inputs(observable, circuit)
        result = self.backend.propagate(terms, gates, filename=filename)
        from propaq.propagators._backend import from_backend

        evolved = from_backend(result, self.basis, expansion.n_units)
        if isinstance(observable, Basis | Expansion):
            return evolved
        return self._legacy_terms(evolved, getattr(observable, "dtype", None))

    def expectation_value(self, observable, circuit, initial_state=0, filename=None):
        expansion, terms, gates = self._inputs(observable, circuit)
        if (
            not isinstance(initial_state, int)
            or initial_state < 0
            or initial_state.bit_length() > expansion.n_units
        ):
            raise ValueError("initial_state must fit in the system's units")
        return self.backend.expectation_value(
            terms, gates, initial_state=initial_state, filename=filename
        )


class PauliPropagator(_NamedPropagator):
    """Propagate Pauli terms through LLVM-compiled Python algebra."""

    basis_kind = 0


class MajoranaPropagator(_NamedPropagator):
    """Propagate Majorana terms through LLVM-compiled Python algebra."""

    basis = Majorana
    term_type = MajoranaMonomial
    term_sum_type = MajoranaTermSum
    basis_kind = 1


class _NamedSurrogate(_NamedBasis):
    def __init__(self, truncation=None, logger=None, noise=None, **options):
        self._propagator = SurrogatePropagator(
            basis=self.basis, truncation=truncation, logger=logger, noise=noise, **options
        )

    @property
    def truncators(self):
        return self._propagator.truncators

    @property
    def noise(self):
        return self._propagator.noise

    def set_truncation(self, truncation=None):
        self._propagator.set_truncation(truncation)

    def set_noise(self, noise=None):
        self._propagator.set_noise(noise)

    def build(self, observable, circuit, initial_state=0):
        observable = self._observable(observable, circuit)
        return self._propagator.build(
            observable,
            self._circuit(circuit, n_units=observable.n_units),
            initial_state=initial_state,
        )

    def load(self, path):
        return self._propagator.load(path)


class PauliSurrogatePropagator(_NamedSurrogate):
    """Build Pauli surrogates through LLVM-compiled Python algebra."""


class MajoranaSurrogatePropagator(_NamedSurrogate):
    """Build Majorana surrogates through LLVM-compiled Python algebra."""

    basis = Majorana
    term_type = MajoranaMonomial
    term_sum_type = MajoranaTermSum
