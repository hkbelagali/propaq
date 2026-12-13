"""Module-like adapter around the one reusable native runtime extension."""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from functools import cache, cached_property
from pathlib import Path
from typing import Any

from xdsl.dialects.builtin import ModuleOp

from propaq import _rust_core
from propaq.basis import Basis
from propaq.compiler.basis_kind import basis_kind
from propaq.compiler.codegen.abi import RUNTIME_ABI_VERSION
from propaq.compiler.codegen.llvm import compile_program
from propaq.compiler.codegen.lowering import CompiledProgram
from propaq.compiler.dialects import bits_per_unit, stable_digest
from propaq.compiler.dialects import clifford_frame as supports_frame
from propaq.compiler.options import BuildOptions
from propaq.compiler.passes.storage import weight_bounded_by_units

_DEFAULT_BATCH_SIZE = 256
_MAX_BATCH_SIZE = 1024


@cache
def _check_runtime_abi() -> None:
    """Check once that the native extension matches the compiler ABI.

    A failed check raises and is not cached. The next call checks again.

    Raises:
        ImportError: If the extension has no ABI query or reports another ABI version.
    """
    get_abi = getattr(_rust_core, "compiled_runtime_abi", None)
    if get_abi is None:
        raise ImportError(
            "the installed propaq native extension lacks the compiled runtime ABI query; "
            "rebuild the extension before compiling basis kernels"
        )
    actual = tuple(get_abi())
    if actual != RUNTIME_ABI_VERSION:
        raise ImportError(
            f"propaq compiled runtime ABI mismatch: expected {RUNTIME_ABI_VERSION}, found {actual}"
        )


class _Backend:
    """Own one native propagator without a per-instance class/closure cycle."""

    def __init__(
        self,
        module: CompiledModule,
        native: Any,
        batch_size: int,
        noise: Any = None,
        truncation: Any = None,
    ) -> None:
        self.module = module
        self.native = native
        self.batch_size = batch_size
        self._noise = noise
        self._truncation = truncation
        self._policy_bindings: dict[tuple[int, int], tuple[object, Any]] = {}

    def _policy(self, value: Any, n_units: int) -> Any:
        """Bind source definitions once for each model and observable geometry."""
        from propaq.policies import CompiledNoise, CompiledTruncator

        if isinstance(value, list | tuple):
            return [self._policy(item, n_units) for item in value]
        if isinstance(value, CompiledNoise | CompiledTruncator):
            key = (id(value), n_units)
            if key not in self._policy_bindings:
                self._policy_bindings[key] = (
                    value,
                    value.compile(self.module.basis, n_units),
                )
            return self._policy_bindings[key][1]
        if isinstance(value, _rust_core.CompiledNoisePolicy | _rust_core.CompiledTruncationPolicy):
            if value.n_units != n_units or value.basis is not self.module.basis:
                raise ValueError("compiled policy and observable have different basis geometry")
        return value

    def _bind(self, terms: Any) -> None:
        """Attach the compiled program for the width of `terms` to the native propagator."""
        program = self.module.program(terms.n_units)
        self.native._set_compiled_basis(self.module.descriptor(terms.n_units))
        self.native.set_noise(self._policy(self._noise, terms.n_units))
        self.native.set_truncation(self._policy(self._truncation, terms.n_units))
        if self.batch_size != _DEFAULT_BATCH_SIZE:
            fixed = program.fixed_action
            if fixed is None:
                raise ValueError("nondefault batch_size requires a compiled fixed-capacity action")
            self.native._set_batch_kernel(
                fixed.address,
                fixed.word_count,
                fixed.n_units,
                fixed.max_branches,
                program,
                batch_size=self.batch_size,
            )

    def propagate(self, terms: Any, circuit: Any, filename: str | None = None) -> Any:
        """Propagate `terms` through `circuit` with the bound compiled program."""
        self._bind(terms)
        return self.native.propagate(terms, circuit, filename=filename)

    def expectation_value(
        self,
        terms: Any,
        circuit: Any,
        initial_state: int | None = None,
        filename: str | None = None,
    ) -> Any:
        """Return the expectation value of `terms` after `circuit`."""
        self._bind(terms)
        return self.native.expectation_value(
            terms, circuit, initial_state=initial_state, filename=filename
        )

    def build(self, terms: Any, n_units: int, circuit: Any, initial_state: int = 0) -> Any:
        """Build a surrogate model, converting plain term pairs to a native term sum."""
        if not isinstance(terms, _rust_core.RuntimeTermSum):
            terms = self.module._term_sum(
                {self.module.Term(words, n_units): coefficient for words, coefficient in terms},
                dtype="complex128",
                n_units=n_units,
            )
        self._bind(terms)
        return self.native.build(
            terms,
            n_units,
            circuit,
            initial_state=initial_state,
        )

    def _set_batch_kernel(self, *args: Any, **kwargs: Any) -> Any:
        """Forward a batch kernel registration to the native propagator."""
        return self.native._set_batch_kernel(*args, **kwargs)

    @property
    def noise(self) -> Any:
        """Return the active noise model of the native propagator."""
        return self._noise

    @property
    def truncators(self) -> Any:
        """Return the active truncators of the native propagator."""
        from propaq.propagators._policies import public_truncators

        return public_truncators(self._truncation)

    def set_noise(self, noise: Any = None) -> Any:
        """Replace the noise model of the native propagator."""
        self.native.set_noise(_without_policy_definitions(noise))
        self._noise = noise

    def set_truncation(self, truncation: Any = None) -> Any:
        """Replace the truncation policy of the native propagator."""
        self.native.set_truncation(_without_policy_definitions(truncation))
        self._truncation = truncation


def _without_policy_definitions(value: Any) -> Any:
    """Keep native settings while deferring source policies until geometry is known."""
    from propaq.policies import CompiledNoise, CompiledTruncator

    if isinstance(value, list | tuple):
        return [item for item in value if not isinstance(item, CompiledNoise | CompiledTruncator)]
    return None if isinstance(value, CompiledNoise | CompiledTruncator) else value


class CompiledModule:
    """Compatibility module for a basis backed by cached LLVM programs."""

    Term = _rust_core.Term
    Logger = _rust_core.Logger
    UniformNoiseModel = _rust_core.UniformNoiseModel
    GateNoiseModel = _rust_core.GateNoiseModel
    KeyedNoiseModel = _rust_core.KeyedNoiseModel
    CompiledNoisePolicy = _rust_core.CompiledNoisePolicy
    CompiledTruncationPolicy = _rust_core.CompiledTruncationPolicy
    CoefficientTruncator = _rust_core.CoefficientTruncator
    FrequencyTruncator = _rust_core.FrequencyTruncator
    FrequencyTruncationPolicy = _rust_core.FrequencyTruncationPolicy
    TruncationPolicy = _rust_core.TruncationPolicy
    WeightTruncator = _rust_core.WeightTruncator
    TermBudget = _rust_core.TermBudget
    Simplify = _rust_core.Simplify
    PropagationResult = _rust_core.PropagationResult

    def __init__(
        self,
        basis: type[Basis],
        *,
        surrogate: bool = False,
        clifford_frame: bool = False,
        generic: bool = False,
        algebra: ModuleOp | None = None,
        source_hash: str | None = None,
    ) -> None:
        """Create the reusable module adapter for one basis class.

        Args:
            basis: Basis class to adapt.
            surrogate: Mark the module as a surrogate module.
            clifford_frame: Compile for a Clifford frame. The basis must declare the
                `clifford_frame` capability.
            generic: Mark the module as a generic symbolic module.
            algebra: Verified xDSL module of the basis. The frontend compiles it on first
                use if this value is `None`.
            source_hash: Stable digest of `algebra`. The constructor computes it if this
                value is `None`.

        Raises:
            TypeError: If a compiler option is not a boolean.
            ImportError: If the native extension does not match the compiler ABI.
            ValueError: If options conflict, or `clifford_frame` is set and the basis
                does not declare it.
        """
        options = BuildOptions(surrogate=surrogate, clifford_frame=clifford_frame, generic=generic)
        _check_runtime_abi()
        self.basis = basis
        if algebra is not None:
            self.algebra = algebra
        self.surrogate = options.surrogate
        self.clifford_frame = options.clifford_frame
        self.generic = options.generic
        self.general_surrogate = options.surrogate
        self.bits_per_unit = bits_per_unit(self.algebra)
        self.bounded_weight = weight_bounded_by_units(self.algebra)
        self.state_bits_per_unit = self.basis.state_bits_per_unit()
        self.source_hash = source_hash if source_hash is not None else stable_digest(self.algebra)
        self.kind = basis_kind(self.basis)
        if clifford_frame and not supports_frame(self.algebra):
            raise ValueError("this basis does not declare the clifford_frame capability")
        self._programs: dict[int, CompiledProgram] = {}
        self._descriptors: dict[int, Any] = {}

    @cached_property
    def algebra(self) -> ModuleOp:
        """Return the verified xDSL module for this basis."""
        from .frontend import compile_basis

        return compile_basis(self.basis)

    @property
    def file_identity(self) -> str:
        """Return the identity string that term files of this module carry."""
        return f"{self.kind}:{self.bits_per_unit}:{self.source_hash[:16]}"

    def program(self, n_units: int) -> CompiledProgram:
        """Return the cached LLVM artifact for this exact system width."""
        if n_units not in self._programs:
            self._programs[n_units] = compile_program(
                self.basis,
                n_units,
                symbols=(),
                clifford_frame=self.clifford_frame,
                algebra=self.algebra,
            )
        return self._programs[n_units]

    def descriptor(self, n_units: int) -> Any:
        """Build and cache the native, owner-retaining run descriptor."""
        if n_units not in self._descriptors:
            program = self.program(n_units)
            addresses: dict[str, int | None] = dict(program.queries)
            addresses["action"] = program.action_address
            addresses["symbolic_action"] = program.symbolic_action_address
            fixed = program.fixed_action
            addresses["fixed_action"] = None if fixed is None else fixed.address
            addresses["fold"] = program.fold_address
            addresses["rotation_sign"] = program.rotation_sign_address
            self._descriptors[n_units] = _rust_core.CompiledBasis(
                basis_name=self.basis.__name__,
                file_identity=self.file_identity,
                source_hash=self.source_hash,
                kind=self.kind,
                n_units=n_units,
                bits_per_unit=self.bits_per_unit,
                state_bits_per_unit=self.state_bits_per_unit,
                word_count=program.word_count,
                flags=program.flags,
                addresses=addresses,
                owner=program,
                max_fixed_branches=program.max_fixed_branches,
                max_positions_per_weight=program.max_positions_per_weight,
            )
        return self._descriptors[n_units]

    def local_table(self) -> tuple[int, list[float]]:
        """Return flattened complex local matrices for generic hybrid contractions."""
        local_dim = getattr(self.basis, "local_dim", 0)
        matrix = getattr(self.basis, "local_matrix", None)
        if not local_dim or not callable(matrix):
            return 0, []
        bits = getattr(self.basis, "tensor_bits_per_site", self.bits_per_unit)
        flat: list[float] = []
        for label in range(1 << bits):
            for row in matrix(label):
                for value in row:
                    value = complex(value)
                    flat.extend((value.real, value.imag))
        return local_dim, flat

    def export_terms(self, terms: Any) -> tuple[bytes, bytes, int]:
        """Pack raw words and complex coefficients for generic hybrid contraction."""
        stride = max(1, (terms.n_units * self.bits_per_unit + 63) // 64)
        word_data = bytearray()
        coefficient_data = bytearray()
        word_format = "<" + "Q" * stride
        for term, coefficient in terms.items():
            words = list(term.words[:stride])
            words.extend([0] * (stride - len(words)))
            word_data.extend(struct.pack(word_format, *words))
            coefficient = complex(coefficient)
            coefficient_data.extend(struct.pack("<dd", coefficient.real, coefficient.imag))
        return bytes(word_data), bytes(coefficient_data), stride

    def _term_sum(
        self, terms: Any = None, *, dtype: str | None = None, n_units: int | None = None
    ) -> Any:
        """Create a native term sum that carries the identity of this module."""
        if n_units is None:
            if terms:
                n_units = next(iter(terms)).n_units
        return _rust_core.RuntimeTermSum(
            terms or {},
            n_units=n_units,
            bits_per_unit=self.bits_per_unit,
            dtype=dtype or self.basis.coefficient_dtype,
            file_identity=self.file_identity,
            source_hash=self.source_hash,
            kind=self.kind,
        )

    @cached_property
    def TermSum(self) -> _TermSumFactory:
        """Return the width-aware native term-sum constructor."""
        return _TermSumFactory(self)

    def _propagator(
        self,
        *,
        symbolic: bool = False,
        batch_size: int = 256,
        noise: Any = None,
        truncation: Any = None,
        n_threads: int | None = None,
        logger: Any = None,
        pin_threads: bool = True,
        progress_bar: bool = False,
        progress_every: int = 1,
    ) -> _Backend:
        """Create a native propagator bound to this module.

        Raises:
            ValueError: If `batch_size` is not an integer from 1 through 1024.
        """
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= _MAX_BATCH_SIZE
        ):
            raise ValueError("batch_size must be an integer from 1 through 1024")
        from propaq.policies import CompiledNoise, CompiledTruncator

        truncators = truncation if isinstance(truncation, list | tuple) else [truncation]
        if isinstance(noise, CompiledTruncator) or any(
            isinstance(item, CompiledNoise) for item in truncators
        ):
            raise TypeError("noise and truncation require their respective policy families")
        if symbolic and any(isinstance(item, CompiledTruncator) for item in truncators):
            raise ValueError("CompiledTruncator only applies to numerical propagation")
        native = _rust_core.RuntimePropagator(
            noise=_without_policy_definitions(noise),
            truncation=_without_policy_definitions(truncation),
            n_threads=n_threads,
            logger=logger,
            pin_threads=pin_threads,
            progress_bar=progress_bar,
            progress_every=progress_every,
            symbolic=symbolic,
            bounded_weight=self.bounded_weight,
        )
        return _Backend(self, native, batch_size, noise, truncation)

    @cached_property
    def Propagator(self) -> _PropagatorFactory:
        """Return the numeric backend factory expected by the frontend."""
        return _PropagatorFactory(self)

    @cached_property
    def SurrogatePropagator(self) -> _PropagatorFactory:
        """Return the symbolic backend factory expected by the frontend."""
        return _PropagatorFactory(self, symbolic=True)

    @cached_property
    def TermStreamer(self) -> _TermStreamerFactory:
        """Return a reader for term files in this basis identity."""
        return _TermStreamerFactory(self)

    @property
    def SurrogateModel(self) -> Any:
        """Return the shared native action surrogate class."""
        return _rust_core.SurrogateModel


class _FileReaderFactory(ABC):
    """Read term files through a native reader with the identity of one compiled module.

    Subclasses select the native reader. The base class adds the basis identity that every
    reader must check against the file header.
    """

    def __init__(self, module: CompiledModule) -> None:
        self._module = module

    @abstractmethod
    def _reader(self) -> Any:
        """Return the native class that provides the `from_file` constructor."""

    def from_file(self, path: str | Path) -> Any:
        """Open a term file and check it against the identity of the module.

        Args:
            path: Location of the term file.

        Returns:
            The native object that the subclass selects.
        """
        module = self._module
        return self._reader().from_file(
            str(path),
            bits_per_unit=module.bits_per_unit,
            file_identity=module.file_identity,
            source_hash=module.source_hash,
            kind=module.kind,
        )


class _TermSumFactory(_FileReaderFactory):
    """Create runtime term sums with one compiled basis identity."""

    def _reader(self) -> Any:
        return _rust_core.RuntimeTermSum

    def __call__(
        self, terms: Any = None, *, dtype: str | None = None, n_units: int | None = None
    ) -> Any:
        """Create a term sum from `terms`, or an empty one if `terms` is `None`."""
        return self._module._term_sum(terms, dtype=dtype, n_units=n_units)


class _PropagatorFactory:
    """Create numeric or symbolic backends for one compiled module."""

    def __init__(self, module: CompiledModule, *, symbolic: bool = False) -> None:
        self._module = module
        self._symbolic = symbolic

    def __call__(
        self,
        *,
        batch_size: int = 256,
        noise: Any = None,
        truncation: Any = None,
        n_threads: int | None = None,
        logger: Any = None,
        pin_threads: bool = True,
        progress_bar: bool = False,
        progress_every: int = 1,
    ) -> _Backend:
        """Create a native propagator for the module."""
        return self._module._propagator(
            symbolic=self._symbolic,
            batch_size=batch_size,
            noise=noise,
            truncation=truncation,
            n_threads=n_threads,
            logger=logger,
            pin_threads=pin_threads,
            progress_bar=progress_bar,
            progress_every=progress_every,
        )


class _TermStreamerFactory(_FileReaderFactory):
    """Read term files with one compiled basis identity."""

    def _reader(self) -> Any:
        return _rust_core.RuntimeTermStreamer


def make_module(
    basis: type[Basis],
    *,
    surrogate: bool = False,
    clifford_frame: bool = False,
    generic: bool = False,
    algebra: ModuleOp | None = None,
    source_hash: str | None = None,
) -> CompiledModule:
    """Return a module-like adapter using one universal native runtime."""
    return CompiledModule(
        basis,
        surrogate=surrogate,
        clifford_frame=clifford_frame,
        generic=generic,
        algebra=algebra,
        source_hash=source_hash,
    )
