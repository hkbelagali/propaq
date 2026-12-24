"""
The abstract propagator interface and its reusable Heisenberg engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, TypeAlias, TypeVar

from propaq._rust_core import PropagationResult
from propaq.datatypes.abstract import AbstractTerm, AbstractTermSum, DiagState
from propaq.datatypes.term_io import save_terms as _save_terms_to_file
from propaq.truncation._apply import ResolvedTruncation, resolve_truncation

if TYPE_CHECKING:
    from collections.abc import Iterable

    from propaq.noise import CompiledNoise, GateNoiseModel, UniformNoiseModel
    from propaq.noise.base import NoiseHooks
    from propaq.truncation import TruncationPolicy

TermT = TypeVar("TermT", bound=AbstractTerm)
RotationT = TypeVar("RotationT")

#: Covariant, since both structural shapes below only ever produce rotations.
_RotationT_co = TypeVar("_RotationT_co", covariant=True)


class _HasLayers(Protocol[_RotationT_co]):
    """
    Structural match for a circuit that has a `layers` attribute.
    """

    @property
    def layers(self) -> Sequence[Sequence[_RotationT_co]]: ...


class _HasRotations(Protocol[_RotationT_co]):
    """
    Structural match for an object that has a flat `rotations` list.
    """

    @property
    def rotations(self) -> Sequence[_RotationT_co]: ...


CircuitLike: TypeAlias = (
    _HasLayers[RotationT]
    | _HasRotations[RotationT]
    | Sequence[RotationT]
    | Sequence[Sequence[RotationT]]
)


class SweepablePropagator(Protocol):
    """
    The structural contract of a propagator for an extrapolator.

    `AbstractPropagator`, `Propagator`, `PauliPropagator`, and `MajoranaPropagator` meet
    this contract. An extrapolator changes the noise or the truncation, runs
    `expectation_value`, and restores the previous setting.
    """

    @property
    def noise(self) -> Any:
        """
        The current noise model, or None.
        """
        ...

    @property
    def truncators(self) -> Sequence[Any]:
        """
        The current truncation pipeline.
        """
        ...

    def set_noise(self, noise: Any) -> None:
        """
        Replace the noise model.

        Args:
            noise: The new noise specification, or None to disable noise.
        """
        ...

    def set_truncation(self, truncation: Any) -> None:
        """
        Replace the truncation pipeline.

        Args:
            truncation: The new truncator, sequence of truncators, or policy. None
                disables truncation.
        """
        ...

    def expectation_value(
        self, observable: Any, circuit: Any, *, initial_state: Any = ...
    ) -> PropagationResult:
        """
        Return the expectation value and run diagnostics.

        Args:
            observable: The observable to propagate.
            circuit: The circuit to propagate through.
            initial_state: The computational reference state.
        """
        ...


class AbstractPropagator(ABC, Generic[TermT, RotationT]):
    """
    Heisenberg-picture propagation in an arbitrary operator basis.

    A subclass must implement `apply_gate`. It can override `apply_layer` to change how a
    gate acts on all terms. It can override `apply_noise` to change the noise step. This
    engine runs in Python. Use `Propagator` for compiled propagation.
    """

    basis_kind: ClassVar[int] = -1
    """
    The integer that identifies the basis for a key-aware noise model.

    0 is Pauli, 1 is Majorana, and 2 is a custom basis. The default -1 declares no
    layout.
    """

    term_sum_type: ClassVar[type[AbstractTermSum] | None] = None
    """
    The container type of a propagated result.

    None selects the class of the observable.
    """

    def __init__(
        self,
        noise: UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None = None,
        truncation: object | Sequence[object] | TruncationPolicy | None = None,
    ) -> None:
        """
        Construct a propagator with optional noise and truncation.

        Args:
            noise: An optional noise model. It can be a `UniformNoiseModel`, a
                `GateNoiseModel`, a `CompiledNoise`, or an object with the hooks of
                `WeightDampingNoise`, `KeyDampingNoise`, or `LayerDampingNoise`.
            truncation: A truncator, a sequence of truncators, a `TruncationPolicy`, or
                None. Surrogate-only and engine-only truncators are not accepted.

        Raises:
            TypeError: If `truncation` has an unsupported form.
        """
        # Set the state directly. An overridden `set_noise` or `set_truncation`
        # must not run before the subclass state exists.
        self._noise = noise
        self._compiled_noise_bindings: dict[tuple[int, int], Any] = {}
        self._compiled_noise_tables: dict[int, list[float]] = {}
        self._store_truncation(truncation)

    @property
    def noise(self) -> UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None:
        """
        The current noise model, or None.
        """
        return getattr(self, "_noise", None)

    def set_noise(
        self,
        noise: UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None = None,
    ) -> None:
        """
        Replace the noise model.

        Args:
            noise: The new noise specification, or None to disable noise.
        """
        self._noise = noise
        self._compiled_noise_bindings.clear()
        self._compiled_noise_tables.clear()

    @property
    def truncators(self) -> list[object]:
        """
        The current truncation pipeline, in application order.
        """
        return list(getattr(self, "_truncators", ()))

    def set_truncation(
        self,
        truncation: object | Sequence[object] | TruncationPolicy | None = None,
    ) -> None:
        """
        Replace the truncation pipeline.

        Args:
            truncation: The new truncator, sequence of truncators, or policy. None
                disables truncation.

        Raises:
            TypeError: If `truncation` has an unsupported form. `resolve_truncation`
                lists the accepted forms.
        """
        self._store_truncation(truncation)

    def _store_truncation(
        self, truncation: object | Sequence[object] | TruncationPolicy | None
    ) -> None:
        """
        Resolve `truncation` and store the pipeline with its cutoff summary.
        """
        truncators = resolve_truncation(truncation)
        cutoff = ResolvedTruncation.from_truncators(truncators)
        self._truncators = truncators
        self._cutoff = cutoff

    @abstractmethod
    def apply_gate(
        self, term: TermT, coeff: complex, rotation: RotationT
    ) -> Iterable[tuple[TermT, complex]]:
        """
        Apply one gate to one basis term.

        Args:
            term: The basis term.
            coeff: The current coefficient of the term.
            rotation: The gate, which is usually an `AbstractRotation`.

        Returns:
            The terms and coefficients of the resulting expansion.
        """

    @staticmethod
    def layers_of(circuit: CircuitLike) -> list[list[RotationT]]:
        """
        Convert a circuit to gate layers in Heisenberg application order.

        Args:
            circuit: An object with `layers` or `rotations`, or a sequence of rotations
                or layers.

        Returns:
            The layers in reverse order, with reversed rotations in each layer.

        Raises:
            TypeError: If `circuit` has an unsupported form.
        """
        layers = getattr(circuit, "layers", None)
        if layers is None:
            rotations = getattr(circuit, "rotations", None)
            if rotations is not None:
                layers = [[r] for r in rotations]
            elif isinstance(circuit, Sequence):
                layers = (
                    [list(layer) for layer in circuit]
                    if circuit and isinstance(circuit[0], list | tuple)
                    else [[r] for r in circuit]
                )
            else:
                raise TypeError(
                    "circuit must expose `layers` or `rotations`, or be a sequence "
                    "of rotations or of layers of rotations, got "
                    f"{type(circuit).__name__}"
                )
        return [list(reversed(layer)) for layer in reversed(list(layers))]

    def apply_layer(
        self, terms: dict[TermT, complex], rotation: RotationT, layer_index: int
    ) -> dict[TermT, complex]:
        """
        Apply one gate to all live terms and combine equal terms.

        Truncation applies to each new contribution before the terms combine. Override this
        method to transform a complete term map or to use another truncation rule.

        Args:
            terms: The mapping from live terms to coefficients.
            rotation: The gate to apply.
            layer_index: The index of the layer in the order of `layers_of`.

        Returns:
            The new term map.
        """
        cutoff = self._cutoff.at_size(len(terms))
        out: dict[TermT, complex] = {}
        for term, coeff in terms.items():
            for child, child_coeff in self.apply_gate(term, coeff, rotation):
                if not cutoff.admits(child.weight, child_coeff):
                    continue
                out[child] = out.get(child, 0j) + child_coeff
        return {term: coeff for term, coeff in out.items() if coeff != 0}

    def apply_noise(
        self, terms: dict[TermT, complex], layer_index: int, n_layers: int
    ) -> dict[TermT, complex]:
        """
        Apply the noise of one layer to all coefficients, then truncate.

        The method can change `terms` in place. If the noise model has more than one hook,
        `damping_factor_term` has the highest priority. The next hooks are `factor_term` and
        `damping_factor`.

        Args:
            terms: The mapping from live terms to coefficients.
            layer_index: The index of the layer in the order of `layers_of`.
            n_layers: The total number of layers in the circuit.

        Returns:
            The new term map.

        Raises:
            NotImplementedError: If the noise model has none of the three hooks.
            ValueError: If a compiled noise model does not match the terms.
        """
        noise = self._noise
        if noise is None or not terms:
            return terms

        from propaq import _rust_core
        from propaq.bases import Majorana, Pauli
        from propaq.basis import Basis, _require_basis_type
        from propaq.policies import CompiledNoise

        first = next(iter(terms))
        if isinstance(noise, CompiledNoise):
            basis = (
                type(first)
                if isinstance(first, Basis)
                else {0: Pauli, 1: Majorana}.get(self.basis_kind)
            )
            if basis is None:
                raise ValueError("compiled noise requires a declared basis layout")
            binding_key = (id(noise), first.n_units)
            if binding_key not in self._compiled_noise_bindings:
                self._compiled_noise_bindings[binding_key] = noise.compile(
                    _require_basis_type(basis), first.n_units
                )
            noise = self._compiled_noise_bindings[binding_key]
        if isinstance(noise, _rust_core.CompiledNoisePolicy):
            compiled_table = None
            if noise.evaluation_scope == "weight_table":
                if not noise.basis.compile().bounded_weight:
                    raise ValueError("weight-table noise requires a proven weight bound")
                binding_id = id(noise)
                if binding_id not in self._compiled_noise_tables or noise.depends & 2:
                    self._compiled_noise_tables[binding_id] = [
                        noise.factor_term([0] * noise.word_count, weight, layer_index, n_layers)
                        for weight in range(noise.n_units + 1)
                    ]
                compiled_table = self._compiled_noise_tables[binding_id]
            for term in terms:
                if term.n_units != noise.n_units:
                    raise ValueError("compiled noise and terms have different geometry")
                terms[term] *= (
                    compiled_table[term.weight]
                    if compiled_table is not None
                    else noise.factor_term(term.words, term.weight, layer_index, n_layers)
                )
            cfg = self._cutoff.at_size(len(terms))
            return {t: c for t, c in terms.items() if c != 0 and cfg.admits(t.weight, c)}

        hook = getattr(noise, "damping_factor_term", None)
        native = getattr(noise, "factor_term", None)
        weight_hook = getattr(noise, "damping_factor", None)
        if hook is not None:
            for term in terms:
                terms[term] *= hook(self.basis_kind, term.words, term.n_units, term.weight)
        elif native is not None:
            if getattr(noise, "depends", 0) & 1:
                for term in terms:
                    terms[term] *= native(
                        self.basis_kind,
                        term.words,
                        term.n_units,
                        term.weight,
                        layer_index,
                        n_layers,
                    )
            else:
                table: dict[int, float] = {}
                for term in list(terms):
                    weight = term.weight
                    factor = table.get(weight)
                    if factor is None:
                        factor = table[weight] = native(
                            self.basis_kind, [], term.n_units, weight, layer_index, n_layers
                        )
                    terms[term] *= factor
        elif weight_hook is not None:
            table = {}
            for term in list(terms):
                weight = term.weight
                factor = table.get(weight)
                if factor is None:
                    factor = table[weight] = weight_hook(weight, 0)
                terms[term] *= factor
        else:
            raise NotImplementedError(
                f"{type(noise).__name__} exposes none of damping_factor_term, "
                "factor_term, or damping_factor"
            )

        cfg = self._cutoff.at_size(len(terms))
        if cfg.weight_cutoff is None and cfg.coeff_cutoff is None:
            return {term: coeff for term, coeff in terms.items() if coeff != 0}
        return {t: c for t, c in terms.items() if c != 0 and cfg.admits(t.weight, c)}

    def _run(
        self, observable: AbstractTermSum[TermT], circuit: CircuitLike
    ) -> tuple[dict[TermT, complex], list[int]]:
        """
        Propagate through a circuit and return the term map and the term counts per gate.
        """
        self._compiled_noise_tables.clear()
        terms: dict[TermT, complex] = {}
        for term, coeff in observable.items():
            value = complex(coeff)
            if value != 0:
                terms[term] = terms.get(term, 0j) + value
        terms = {term: coeff for term, coeff in terms.items() if coeff != 0}
        cutoff = self._cutoff.at_size(len(terms))
        terms = {term: coeff for term, coeff in terms.items() if cutoff.admits(term.weight, coeff)}

        layers = self.layers_of(circuit)
        n_layers = len(layers)
        n_terms: list[int] = []
        has_noise = self._noise is not None

        for layer_index, layer in enumerate(layers):
            if has_noise:
                terms = self.apply_noise(terms, layer_index, n_layers)
            for rotation in layer:
                terms = self.apply_layer(terms, rotation, layer_index)
                n_terms.append(len(terms))
        return terms, n_terms

    def propagate(
        self, observable: AbstractTermSum[TermT], circuit: CircuitLike, filename: str | None = None
    ) -> AbstractTermSum[TermT]:
        r"""
        Propagate an observable backward through a circuit.

        The engine applies the layers in reverse order. The result is \(U^\dagger O U\).

        Args:
            observable: The term sum to propagate, in the basis of this propagator.
            circuit: A circuit in a form that `layers_of` accepts.
            filename: An optional path for the evolved terms, as a compressed file.

        Returns:
            The evolved term sum. Its class is `term_sum_type`, or the class of
            `observable` if that attribute is None.
        """
        terms, _ = self._run(observable, circuit)
        out = self._wrap(terms, observable)
        if filename is not None:
            self.save_terms(out, filename)
        return out

    def expectation_value(
        self,
        observable: AbstractTermSum[TermT],
        circuit: CircuitLike,
        initial_state: DiagState = 0,
        filename: str | None = None,
    ) -> PropagationResult:
        r"""
        Compute the expectation value of an observable after a circuit.

        The method evaluates \(\langle f | U^\dagger O U | f \rangle\). It adds the
        `trace_with_diag_state` value of each evolved term.

        Args:
            observable: The term sum to propagate, in the basis of this propagator.
            circuit: A circuit in a form that `layers_of` accepts.
            initial_state: The reference state for `trace_with_diag_state`. `PauliString`
                and `MajoranaMonomial` read it as an integer bitmask.
            filename: An optional path for the evolved terms, as a compressed file.

        Returns:
            The expectation value and the run diagnostics.

        Raises:
            ValueError: If the value has a non-negligible imaginary part.
        """
        terms, n_terms = self._run(observable, circuit)
        out = self._wrap(terms, observable)
        if filename is not None:
            self.save_terms(out, filename)

        value = sum(
            (
                coeff * complex(term.trace_with_diag_state(initial_state))
                for term, coeff in terms.items()
            ),
            0j,
        )
        if abs(value.imag) > 1e-9 * max(abs(value.real), 1.0):
            raise ValueError(
                f"expectation_value produced a non-negligible imaginary part ({value!r}). "
                "PropagationResult is real-valued, matching PauliPropagator/"
                "MajoranaPropagator. Pass a Hermitian observable (see "
                "DictTermSum.hermitian), or call propagate() and inspect the "
                "evolved term sum directly."
            )
        floor = self._cutoff.coeff_cutoff
        terms_below_cutoff = (
            0 if floor is None else sum(1 for c in terms.values() if abs(c) < floor)
        )
        return PropagationResult(
            expectation_value=value.real,
            n_terms=n_terms,
            sparse_key_bytes=sum(len(term.to_bytes()) for term in terms),
            terms_below_cutoff=terms_below_cutoff,
        )

    def save_terms(self, terms: AbstractTermSum[TermT], filename: str) -> None:
        """
        Write a term sum to a gzip-compressed binary file.

        The method uses the `save` method of the term sum if it exists. Otherwise, it uses the
        `to_bytes` method of each term.

        Args:
            terms: The term sum to write.
            filename: The path of the output file.
        """
        save = getattr(terms, "save", None)
        if callable(save):
            save(filename)
            return
        _save_terms_to_file(terms.items(), filename)

    def _wrap(
        self, terms: dict[TermT, complex], like: AbstractTermSum[TermT]
    ) -> AbstractTermSum[TermT]:
        """
        Convert a term map to a term sum.
        """
        container = self.term_sum_type or type(like)
        demoted = {term: self._demote(coeff) for term, coeff in terms.items()}
        # `AbstractTermSum` declares no constructor. Every built-in term sum
        # accepts a term map, which is the convention for a custom `term_sum_type`.
        return container(demoted)  # type: ignore[call-arg]

    @staticmethod
    def _demote(coeff: complex) -> complex | float:
        """
        Convert a coefficient to a float if its imaginary part is negligible.
        """
        if abs(coeff.imag) <= 1e-9 * max(abs(coeff.real), 1.0):
            return coeff.real
        return coeff
