"""Abstract propagator interface, and the reusable Heisenberg engine behind it."""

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
    """Structural match for a circuit that exposes ``.layers``."""

    @property
    def layers(self) -> Sequence[Sequence[_RotationT_co]]: ...


class _HasRotations(Protocol[_RotationT_co]):
    """Structural match for an object that exposes a flat ``.rotations`` list."""

    @property
    def rotations(self) -> Sequence[_RotationT_co]: ...


CircuitLike: TypeAlias = (
    _HasLayers[RotationT]
    | _HasRotations[RotationT]
    | Sequence[RotationT]
    | Sequence[Sequence[RotationT]]
)


class SweepablePropagator(Protocol):
    """Structural contract of a propagator that an extrapolator can drive.

    `AbstractPropagator` and its subclasses meet this contract. The native
    propagators `Propagator`, `PauliPropagator` and `MajoranaPropagator` meet
    it without inheritance. An extrapolator changes the noise or the truncation,
    runs `expectation_value`, and restores the previous setting.
    """

    @property
    def noise(self) -> Any:
        """The current noise model, or None."""
        ...

    @property
    def truncators(self) -> Sequence[Any]:
        """The current truncation pipeline."""
        ...

    def set_noise(self, noise: Any) -> None:
        """Replace the noise model."""
        ...

    def set_truncation(self, truncation: Any) -> None:
        """Replace the truncation pipeline."""
        ...

    def expectation_value(
        self, observable: Any, circuit: Any, *, initial_state: Any = ...
    ) -> PropagationResult:
        """Return the expectation value and run diagnostics."""
        ...


class AbstractPropagator(ABC, Generic[TermT, RotationT]):
    """Heisenberg-picture propagation over an arbitrary operator basis.

    A subclass must implement `apply_gate`. It may override `apply_layer` and
    `apply_noise` to change how a whole layer or the noise step runs.

    Arguments:
        noise: Optional noise model. This is `UniformNoiseModel`,
            `GateNoiseModel`, `CompiledNoise`, or any object that has the
            hooks of `WeightDampingNoise`, `KeyDampingNoise` or `LayerDampingNoise`.
        truncation: A truncator, a sequence of truncators, a
            `TruncationPolicy`, or None. Surrogate-only and engine-only
            truncators are rejected.

    Raises:
        TypeError: If `truncation` has an unsupported form.
    """

    basis_kind: ClassVar[int] = -1
    """The integer that identifies the basis for a key-aware noise model.

    ``0`` is Pauli, ``1`` is Majorana and ``2`` is a custom basis.
    The default ``-1`` has no declared layout.
    """

    term_sum_type: ClassVar[type[AbstractTermSum] | None] = None
    """Container type built for a propagated result."""

    def __init__(
        self,
        noise: UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None = None,
        truncation: object | Sequence[object] | TruncationPolicy | None = None,
    ) -> None:
        """Construct a propagator with an optional noise model and truncation pipeline."""
        # Set the state directly. An overridden `set_noise` or `set_truncation`
        # must not run before the subclass state exists.
        self._noise = noise
        self._compiled_noise_bindings: dict[tuple[int, int], Any] = {}
        self._compiled_noise_tables: dict[int, list[float]] = {}
        self._store_truncation(truncation)

    @property
    def noise(self) -> UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None:
        """The current noise model, or None."""
        return getattr(self, "_noise", None)

    def set_noise(
        self,
        noise: UniformNoiseModel | GateNoiseModel | CompiledNoise | NoiseHooks | None = None,
    ) -> None:
        """Replace the noise model.

        Arguments:
            noise: The new model, or None to disable noise.
        """
        self._noise = noise
        self._compiled_noise_bindings.clear()
        self._compiled_noise_tables.clear()

    @property
    def truncators(self) -> list[object]:
        """The current truncation pipeline, in application order."""
        return list(getattr(self, "_truncators", ()))

    def set_truncation(
        self,
        truncation: object | Sequence[object] | TruncationPolicy | None = None,
    ) -> None:
        """Replace the truncation pipeline.

        Arguments:
            truncation: A truncator, a sequence of truncators, a legacy
                `TruncationPolicy`, or None.

        Raises:
            TypeError: If ``truncation`` is not one of the accepted forms, or
                names a surrogate-only (`FrequencyTruncator`/`Simplify`) or
                engine-only (`CompiledTruncator`) truncator. See
                `resolve_truncation`.
        """
        self._store_truncation(truncation)

    def _store_truncation(
        self, truncation: object | Sequence[object] | TruncationPolicy | None
    ) -> None:
        """Resolve `truncation` and store the pipeline with its cutoff summary."""
        truncators = resolve_truncation(truncation)
        cutoff = ResolvedTruncation.from_truncators(truncators)
        self._truncators = truncators
        self._cutoff = cutoff

    @abstractmethod
    def apply_gate(
        self, term: TermT, coeff: complex, rotation: RotationT
    ) -> Iterable[tuple[TermT, complex]]:
        r"""Branch one basis term under one gate.

        Arguments:
            term: The basis term being conjugated.
            coeff: The term's current coefficient.
            rotation: The gate, typically an `AbstractRotation` carrying a
                ``generator`` and an ``angle``.

        Returns:
            The ``(child_term, child_coeff)`` pairs of the expansion.
        """

    @staticmethod
    def layers_of(circuit: CircuitLike) -> list[list[RotationT]]:
        """Normalize a circuit into its gate layers, in Heisenberg application order.

        Arguments:
            circuit: The circuit to normalize.

        Returns:
            One (reversed) list of rotations per (reversed) layer.

        Raises:
            TypeError: If ``circuit`` is none of the accepted forms.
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
        """Apply one gate to every live term, folding branches back together.

        Override this to transform a whole term map at once.

        Truncation applies to each emitted contribution before merging. A
        subclass can override this hook to use another approximation rule.

        Arguments:
            terms: The live terms, as a ``dict`` that maps each term to its coefficient.
            rotation: The gate to apply.
            layer_index: Index of this gate's layer, in the reversed
                (Heisenberg) order `layers_of` produces.

        Returns:
            The evolved term map.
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
        """Damp every live coefficient by this layer's noise, then reclaim.

        Arguments:
            terms: The live terms, as a ``dict`` that maps each term to its coefficient.
            layer_index: Index of the layer about to be applied, in the
                reversed (Heisenberg) order `layers_of` produces.
            n_layers: Total number of layers in the circuit.

        Raises:
            NotImplementedError: If the noise model has none of the hooks
                ``damping_factor_term``, ``factor_term`` and ``damping_factor``.
                A key hook takes precedence over `factor_term`, which takes
                precedence over `damping_factor`. No one hook is required by the
                nominal interface. The check runs on the first noisy layer.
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
        """Back-propagate ``circuit``, returning the raw term map and per-gate live counts."""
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
        r"""Back-propagate *circuit* through *observable* in the Heisenberg picture.

        Layers, and the gates within each layer, are applied in reverse, so the
        result is \(U^\dagger O U\).

        If *filename* is given, the final term sum is saved to a gzip-compressed
        binary file at that path.

        Arguments:
            observable: The term sum to back-propagate (matching this
                propagator's basis).
            circuit: The circuit to propagate through. It can be any value that
                `layers_of` accepts.
            filename: Optional path to save the evolved term sum to,
                gzip-compressed.

        Returns:
            The evolved term sum, in the same container class as *observable*
            unless `term_sum_type` says otherwise.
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
        r"""Compute the expectation value of *observable* after evolving through *circuit*.

        Evaluates \(\langle f | U^\dagger O U | f \rangle\) by summing each
        evolved term's `AbstractTerm.trace_with_diag_state` against
        *initial_state*.

        Arguments:
            observable: The term sum whose expectation value is computed.
            circuit: The circuit to propagate through.
            initial_state: The reference state, passed through unchanged to
                `AbstractTerm.trace_with_diag_state`. Both `PauliString` and
                `MajoranaMonomial` read it as an integer bitmask.
            filename: Optional path to save the evolved term sum to,
                gzip-compressed.

        Returns:
            The expectation value, plus the diagnostics collected during the
            run.

        Raises:
            ValueError: If the summed value has a non-negligible imaginary
                part. `PropagationResult` is real-valued, matching the two
                built-in propagators.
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
        """Write *terms* to a gzip-compressed binary file at *filename*.

        Delegates to the term sum's own ``save`` when it has one, otherwise
        uses the `from_bytes` and `to_bytes` methods to serialize terms.

        Arguments:
            terms: The term sum to write.
            filename: Destination path.
        """
        save = getattr(terms, "save", None)
        if callable(save):
            save(filename)
            return
        _save_terms_to_file(terms.items(), filename)

    def _wrap(
        self, terms: dict[TermT, complex], like: AbstractTermSum[TermT]
    ) -> AbstractTermSum[TermT]:
        """Put a raw term map back into a term sum container."""
        container = self.term_sum_type or type(like)
        demoted = {term: self._demote(coeff) for term, coeff in terms.items()}
        # `AbstractTermSum` declares no constructor. Every built-in term sum
        # accepts a term map, which is the convention for a custom `term_sum_type`.
        return container(demoted)  # type: ignore[call-arg]

    @staticmethod
    def _demote(coeff: complex) -> complex | float:
        """Collapse *coeff* to a real `float` if its imaginary part is negligible."""
        if abs(coeff.imag) <= 1e-9 * max(abs(coeff.real), 1.0):
            return coeff.real
        return coeff
