"""
Compile policy definitions and bind owned native parameters and counters.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, overload
from weakref import WeakValueDictionary

from xdsl.dialects.builtin import ModuleOp

from propaq.basis import Basis, _require_basis_type
from propaq.policies import CompiledNoise, CompiledTruncator, PolicyBasisKind, PolicyCompileError

from .basis_kind import basis_kind
from .codegen.jit import JitModule, jit_compile
from .dialects import stable_digest
from .policy_frontend import KEY, Model, _import_policy, _Parameters
from .policy_lowering import BATCH_SYMBOL, SCALAR_SYMBOL, _lower_policy

if TYPE_CHECKING:
    from propaq._rust_core import CompiledNoisePolicy, CompiledTruncationPolicy

_ABI_VERSION = 1
_COMPILER_VERSION = 1


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _PolicyCode:
    jit: JitModule
    _ir: ModuleOp
    llvm_ir: str
    basis: type[Basis]
    bits_per_unit: int
    n_units: int
    word_count: int
    basis_kind: PolicyBasisKind
    dependencies: int
    param_counts: tuple[int, int, int]
    truncation: bool
    scalar: int
    batch: int

    @property
    def ir(self) -> ModuleOp:
        """
        Return the verified IR without exposing the cached instance to mutation.
        """
        return self._ir.clone()


_CODE_CACHE: WeakValueDictionary[tuple[object, ...], _PolicyCode] = WeakValueDictionary()
_CODE_LOCK = RLock()


@overload
def compile_policy(
    model: CompiledNoise, basis: type[Basis], n_units: int
) -> CompiledNoisePolicy: ...


@overload
def compile_policy(
    model: CompiledTruncator, basis: type[Basis], n_units: int
) -> CompiledTruncationPolicy: ...


def compile_policy(
    model: Model, basis: type[Basis], n_units: int
) -> CompiledNoisePolicy | CompiledTruncationPolicy:
    """
    Bind a policy to one geometry and allocate its counters.

    Args:
        model: Definition with source-visible methods and supported parameters.
        basis: Basis class whose geometry defines the term view.
        n_units: Number of basis units.

    Returns:
        A native policy handle with independent parameters and counters.
    """
    from propaq import _rust_core

    code, params, evaluation = _prepare(model, basis, n_units)
    cls = (
        _rust_core.CompiledNoisePolicy
        if isinstance(model, CompiledNoise)
        else _rust_core.CompiledTruncationPolicy
    )
    return cls._from_compiler(
        _ABI_VERSION,
        code.scalar,
        code.batch,
        code.dependencies,
        code.n_units,
        code.word_count,
        code.basis_kind,
        params.reals,
        params.words,
        params.counters,
        *code.param_counts,
        evaluation,
        code,
    )


def _prepare(
    model: Model, basis: type[Basis], n_units: int
) -> tuple[_PolicyCode, _Parameters, str]:
    from llvmlite import binding

    if not isinstance(model, CompiledNoise | CompiledTruncator):
        raise TypeError("expected a compiled noise or truncation definition")
    basis = _require_basis_type(basis)
    if (
        isinstance(model, CompiledNoise)
        and model.required_basis is not None
        and basis is not model.required_basis
    ):
        raise ValueError(
            f"{type(model).__name__} requires the {model.required_basis.__name__} basis"
        )
    if isinstance(n_units, bool):
        raise TypeError("n_units must be an integer")
    n_units = operator.index(n_units)
    if n_units < 0:
        raise ValueError("n_units must be nonnegative")
    bits = basis.bits_per_unit()
    width = n_units * bits
    word_count = max(1, (width + 63) // 64)
    if word_count > 64 or bits <= 0:
        raise ValueError("compiled policy geometry requires at most 64 key words")
    kind = PolicyBasisKind[basis_kind(basis).upper()]
    module, entry, params, dependencies = _import_policy(model, bits, width, word_count)
    evaluation = model.evaluation_scope if isinstance(model, CompiledNoise) else "auto"
    if evaluation not in ("auto", "term", "weight_table"):
        raise ValueError("evaluation_scope must be 'auto', 'term', or 'weight_table'")
    if evaluation == "weight_table" and dependencies & KEY:
        raise ValueError("weight_table requires a rule independent of keys")
    triple = binding.get_default_triple()
    key = (
        _ABI_VERSION,
        _COMPILER_VERSION,
        triple,
        str(binding.get_host_cpu_name()),
        binding.get_host_cpu_features().flatten(),
        basis,
        bits,
        n_units,
        stable_digest(module),
    )
    with _CODE_LOCK:
        code = _CODE_CACHE.get(key)
        if code is None:
            llvm_ir = _lower_policy(
                module, entry, params, dependencies, n_units, width, word_count, kind, triple
            )
            owner = jit_compile(llvm_ir)
            scalar = owner.engine.get_function_address(SCALAR_SYMBOL)
            batch = owner.engine.get_function_address(BATCH_SYMBOL)
            if not scalar or not batch:
                raise PolicyCompileError("LLVM did not export both policy entry points")
            code = _PolicyCode(
                jit=owner,
                _ir=module,
                llvm_ir=llvm_ir,
                basis=basis,
                bits_per_unit=bits,
                n_units=n_units,
                word_count=word_count,
                basis_kind=kind,
                dependencies=dependencies,
                param_counts=(len(params.reals), len(params.words), len(params.counters)),
                truncation=entry == "keep",
                scalar=scalar,
                batch=batch,
            )
            _CODE_CACHE[key] = code
    return code, params, evaluation
