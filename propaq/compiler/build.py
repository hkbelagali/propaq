"""Cache LLVM basis modules against the shared native runtime."""

from __future__ import annotations

from importlib.metadata import version
from types import FunctionType
from typing import TYPE_CHECKING, TypedDict

from propaq.basis import Basis
from propaq.compiler.dialects import clifford_frame as supports_frame
from propaq.compiler.dialects import stable_digest
from propaq.compiler.frontend import compile_basis
from propaq.compiler.options import BuildOptions
from propaq.compiler.passes.rotation import analyze_rotation
from propaq.compiler.passes.symbolic import validate_symbolic

if TYPE_CHECKING:
    from propaq.compiler.runtime import CompiledModule


class BuildSettings(TypedDict):
    """Describe the active LLVM and xDSL build environment."""

    pipeline: str
    xdsl: str
    llvmlite: str
    llvm: tuple[int, ...]
    triple: str
    cpu: str
    features: str
    optimization: int


_modules: dict[tuple[object, ...], CompiledModule] = {}


def _basis_signature(basis: type[Basis]) -> tuple[object, ...]:
    """Return a cheap fingerprint of inherited methods and traced scalar constants."""
    members: list[tuple[object, ...]] = []
    for parent in basis.__mro__:
        for name, value in vars(parent).items():
            if isinstance(value, property):
                function = value.fget
            elif isinstance(value, staticmethod | classmethod):
                function = value.__func__
            else:
                function = value
            if isinstance(function, FunctionType):
                constants = tuple(
                    (key, function.__globals__[key])
                    for key in function.__code__.co_names
                    if isinstance(function.__globals__.get(key), bool | int | float | complex)
                )
                members.append((name, value, function.__code__, constants))
            elif isinstance(value, bool | int | float | complex | str):
                members.append((name, value))
    return tuple(members)


def build_settings() -> BuildSettings:
    """Identify the actual LLVM target and compiler pipeline."""
    from llvmlite import binding

    return {
        "pipeline": "llvm-basis-1",
        "xdsl": version("xdsl"),
        "llvmlite": version("llvmlite"),
        "llvm": binding.llvm_version_info,
        "triple": binding.get_default_triple(),
        "cpu": str(binding.get_host_cpu_name()),
        "features": binding.get_host_cpu_features().flatten(),
        "optimization": 3,
    }


def build_module(basis: type[Basis], options: BuildOptions) -> CompiledModule:
    """Compile a basis for the given options and cache the module.

    The call does not generate source and does not start an external toolchain. A second
    call with the same basis, basis source, and options returns the cached module.

    Args:
        basis: Basis class to compile.
        options: Validated program variants to compile.

    Returns:
        The cached module adapter for the basis and options.

    Raises:
        ValueError: If `options.clifford_frame` is set and the basis has no real two-branch
            XOR rotation, or does not declare the `clifford_frame` capability.
    """
    key = basis, _basis_signature(basis), options
    if key in _modules:
        return _modules[key]
    algebra = compile_basis(basis)
    if options.surrogate:
        validate_symbolic(algebra)
    if options.clifford_frame:
        if analyze_rotation(algebra) is None:
            raise ValueError(
                "this basis needs a real two-branch XOR rotation for tableau compilation"
            )
        if not supports_frame(algebra):
            raise ValueError("this basis does not declare the clifford_frame capability")
    from propaq.compiler.runtime import make_module

    module = make_module(
        basis,
        surrogate=options.surrogate,
        clifford_frame=options.clifford_frame,
        generic=options.generic,
        algebra=algebra,
        source_hash=stable_digest(algebra),
    )
    _modules[key] = module
    return module


def build(
    basis: type[Basis],
    *,
    surrogate: bool = False,
    clifford_frame: bool = False,
    generic: bool = False,
) -> CompiledModule:
    """Compile a basis without generating source or invoking a toolchain.

    This function keeps the keyword interface. It collects the keywords in a
    `BuildOptions` record and calls `build_module`.

    Args:
        basis: Basis class to compile.
        surrogate: Compile the symbolic action used by surrogate models.
        clifford_frame: Compile the tableau support of a Clifford frame.
        generic: Compile the generic symbolic action. This option requires `surrogate`.

    Returns:
        The cached module adapter for the basis and options.

    Raises:
        TypeError: If an option is not a `bool`.
        ValueError: If the options conflict or the basis lacks a requested capability.
    """
    options = BuildOptions(surrogate=surrogate, clifford_frame=clifford_frame, generic=generic)
    return build_module(basis, options)
