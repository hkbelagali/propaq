"""Module-like adapter around the one reusable native runtime extension."""

from __future__ import annotations

import struct
from functools import cached_property

from propaq import _rust_core
from propaq.compiler.codegen.abi import RUNTIME_ABI_VERSION
from propaq.compiler.codegen.llvm import compile_program
from propaq.compiler.dialects import bits_per_unit, stable_digest
from propaq.compiler.dialects import clifford_frame as supports_frame
from propaq.compiler.passes.storage import weight_bounded_by_units

_ABI_CHECKED = False


def _check_runtime_abi():
    global _ABI_CHECKED
    if _ABI_CHECKED:
        return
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
    _ABI_CHECKED = True


class CompiledModule:
    """Compatibility module for a basis backed by cached LLVM programs."""

    Term = _rust_core.Term
    Logger = _rust_core.Logger
    UniformNoiseModel = _rust_core.UniformNoiseModel
    GateNoiseModel = _rust_core.GateNoiseModel
    KeyedNoiseModel = _rust_core.KeyedNoiseModel
    NativeNoiseModel = _rust_core.NativeNoiseModel
    NativeTruncator = _rust_core.NativeTruncator
    CoefficientTruncator = _rust_core.CoefficientTruncator
    FrequencyTruncator = _rust_core.FrequencyTruncator
    FrequencyTruncationPolicy = _rust_core.FrequencyTruncationPolicy
    TruncationPolicy = _rust_core.TruncationPolicy
    WeightTruncator = _rust_core.WeightTruncator
    TermBudget = _rust_core.TermBudget
    Simplify = _rust_core.Simplify
    PropagationResult = _rust_core.PropagationResult

    def __init__(self, basis, *, surrogate=False, clifford_frame=False, generic=False):
        """Create the reusable module adapter for one basis class."""
        _check_runtime_abi()
        self.basis = basis
        self.surrogate = surrogate
        self.clifford_frame = clifford_frame
        self.generic = generic
        self.general_surrogate = bool(surrogate)
        self.bits_per_unit = bits_per_unit(self.algebra)
        self.bounded_weight = weight_bounded_by_units(self.algebra)
        self.state_bits_per_unit = self.basis.state_bits_per_unit()
        self.source_hash = stable_digest(self.algebra)
        self.kind = self._basis_kind()
        if clifford_frame and not supports_frame(self.algebra):
            raise ValueError("this basis does not declare the clifford_frame capability")
        self._programs = {}
        self._descriptors = {}

    @cached_property
    def algebra(self):
        """Return the verified xDSL module for this basis."""
        from .frontend import compile_basis

        return compile_basis(self.basis)

    def _basis_kind(self):
        from propaq.bases import Majorana, Pauli

        if self.basis is Pauli:
            return "Pauli"
        if self.basis is Majorana:
            return "Majorana"
        return "Custom"

    def program(self, n_units):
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

    def descriptor(self, n_units):
        """Build and cache the native, owner-retaining run descriptor."""
        if n_units not in self._descriptors:
            program = self.program(n_units)
            queries = getattr(program, "queries", None) or getattr(program, "query_addresses", {})
            addresses = dict(queries)
            addresses["action"] = getattr(program, "action_address", None)
            addresses["symbolic_action"] = getattr(program, "symbolic_action_address", None)
            fixed = getattr(program, "fixed_action", None)
            addresses["fixed_action"] = getattr(fixed, "address", fixed)
            addresses["fold"] = getattr(program, "fold_address", None)
            self._descriptors[n_units] = _rust_core.CompiledBasis(
                basis_name=self.basis.__name__,
                file_identity=f"{self.kind}:{self.bits_per_unit}:{self.source_hash[:16]}",
                source_hash=self.source_hash,
                kind=self.kind,
                n_units=n_units,
                bits_per_unit=self.bits_per_unit,
                state_bits_per_unit=self.state_bits_per_unit,
                word_count=program.word_count,
                flags=getattr(program, "flags", self._flags(program, queries)),
                addresses=addresses,
                owner=program,
                max_fixed_branches=getattr(
                    program, "max_fixed_branches", getattr(fixed, "max_branches", 0)
                ),
                max_positions_per_weight=getattr(program, "max_positions_per_weight", None),
            )
        return self._descriptors[n_units]

    def local_table(self):
        """Return flattened complex local matrices for generic hybrid contractions."""
        local_dim = getattr(self.basis, "local_dim", 0)
        matrix = getattr(self.basis, "local_matrix", None)
        if not local_dim or not callable(matrix):
            return 0, []
        bits = getattr(self.basis, "tensor_bits_per_site", self.bits_per_unit)
        flat = []
        for label in range(1 << bits):
            for row in matrix(label):
                for value in row:
                    value = complex(value)
                    flat.extend((value.real, value.imag))
        return local_dim, flat

    def export_terms(self, terms):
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

    def _flags(self, program, queries):
        flags = 1 << 0  # Every compiled module has an action implementation.
        if getattr(program, "has_generator_phase", False):
            flags |= 1 << 1
        if getattr(program, "symbolic_action_address", None):
            flags |= 1 << 2
        if getattr(program, "has_noise_action", False):
            flags |= 1 << 3
        if queries.get("keep"):
            flags |= 1 << 4
        if queries.get("noise_key"):
            flags |= 1 << 5
        if self.clifford_frame:
            flags |= 1 << 6
        if getattr(program, "has_product", False):
            flags |= 1 << 7
        if getattr(program, "has_adjoint", False):
            flags |= 1 << 8
        return flags

    def _term_sum(self, terms=None, *, dtype=None, n_units=None):
        if n_units is None:
            if terms:
                n_units = next(iter(terms)).n_units
        return _rust_core.RuntimeTermSum(
            terms or {},
            n_units=n_units,
            bits_per_unit=self.bits_per_unit,
            dtype=dtype or self.basis.coefficient_dtype,
            file_identity=f"{self.kind}:{self.bits_per_unit}:{self.source_hash[:16]}",
            source_hash=self.source_hash,
            kind=self.kind,
        )

    @property
    def TermSum(self):
        """Return the width-aware native term-sum constructor."""
        module = self

        class BasisTermSum:
            def __new__(cls, terms=None, *, dtype=None, n_units=None):
                return module._term_sum(terms, dtype=dtype, n_units=n_units)

            @staticmethod
            def from_file(path):
                return _rust_core.RuntimeTermSum.from_file(
                    str(path),
                    bits_per_unit=module.bits_per_unit,
                    file_identity=f"{module.kind}:{module.bits_per_unit}:{module.source_hash[:16]}",
                    source_hash=module.source_hash,
                    kind=module.kind,
                )

        return BasisTermSum

    def _propagator(self, *, symbolic=False, batch_size=256, **options):
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= 1024
        ):
            raise ValueError("batch_size must be an integer from 1 through 1024")
        native = _rust_core.RuntimePropagator(
            noise=options.get("noise"),
            truncation=options.get("truncation"),
            n_threads=options.get("n_threads"),
            logger=options.get("logger"),
            pin_threads=options.get("pin_threads", True),
            progress_bar=options.get("progress_bar", False),
            progress_every=options.get("progress_every", 1),
            symbolic=symbolic,
            bounded_weight=self.bounded_weight,
        )
        module = self

        class Backend:
            def _bind(self, terms):
                program = module.program(terms.n_units)
                native._set_compiled_basis(module.descriptor(terms.n_units))
                if batch_size != 256:
                    fixed = getattr(program, "fixed_action", None)
                    if fixed is None:
                        raise ValueError(
                            "nondefault batch_size requires a compiled fixed-capacity action"
                        )
                    native._set_batch_kernel(
                        fixed.address,
                        fixed.word_count,
                        fixed.n_units,
                        fixed.max_branches,
                        program,
                        batch_size=batch_size,
                    )

            def propagate(self, terms, circuit, filename=None):
                self._bind(terms)
                return native.propagate(terms, circuit, filename=filename)

            def expectation_value(self, terms, circuit, initial_state=None, filename=None):
                self._bind(terms)
                return native.expectation_value(
                    terms, circuit, initial_state=initial_state, filename=filename
                )

            def build(self, terms, n_units, circuit, initial_state=0):
                if not isinstance(terms, _rust_core.RuntimeTermSum):
                    terms = module._term_sum(
                        {module.Term(words, n_units): coefficient for words, coefficient in terms},
                        dtype="complex128",
                        n_units=n_units,
                    )
                self._bind(terms)
                return native.build(
                    terms,
                    n_units,
                    circuit,
                    initial_state=initial_state,
                )

            def _set_batch_kernel(self, *args, **kwargs):
                return native._set_batch_kernel(*args, **kwargs)

            @property
            def noise(self):
                return native.noise

            @property
            def truncators(self):
                return native.truncators

            def set_noise(self, noise=None):
                return native.set_noise(noise)

            def set_truncation(self, truncation=None):
                return native.set_truncation(truncation)

        return Backend()

    @property
    def Propagator(self):
        """Return the numeric backend factory expected by the frontend."""
        module = self

        class BasisPropagator:
            def __new__(cls, **options):
                return module._propagator(**options)

        return BasisPropagator

    @property
    def SurrogatePropagator(self):
        """Return the symbolic backend factory expected by the frontend."""
        module = self

        class BasisSurrogatePropagator:
            def __new__(cls, **options):
                return module._propagator(symbolic=True, **options)

        return BasisSurrogatePropagator

    @property
    def TermStreamer(self):
        """Return a reader for term files in this basis identity."""
        module = self

        class BasisTermStreamer:
            @staticmethod
            def from_file(path):
                return _rust_core.RuntimeTermStreamer.from_file(
                    str(path),
                    bits_per_unit=module.bits_per_unit,
                    file_identity=f"{module.kind}:{module.bits_per_unit}:{module.source_hash[:16]}",
                    source_hash=module.source_hash,
                    kind=module.kind,
                )

        return BasisTermStreamer

    @property
    def SurrogateModel(self):
        """Return the shared native action surrogate class."""
        return _rust_core.SurrogateModel


def make_module(basis, *, surrogate=False, clifford_frame=False, generic=False):
    """Return a module-like adapter using one universal native runtime."""
    return CompiledModule(
        basis,
        surrogate=surrogate,
        clifford_frame=clifford_frame,
        generic=generic,
    )
