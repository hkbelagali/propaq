"""Cache LLVM basis modules against the shared native runtime."""

from importlib.metadata import version

from propaq.compiler.dialects import clifford_frame as supports_frame
from propaq.compiler.dialects import stable_digest
from propaq.compiler.frontend import compile_basis
from propaq.compiler.passes.rotation import analyze_rotation
from propaq.compiler.passes.symbolic import validate_symbolic

_modules = {}


def build_settings():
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


def build(basis, *, surrogate=False, clifford_frame=False, generic=False):
    """Compile a basis without generating source or invoking a toolchain."""
    if not all(isinstance(value, bool) for value in (surrogate, clifford_frame, generic)):
        raise TypeError("compiler options must be booleans")
    if generic and not surrogate:
        raise ValueError("generic compilation requires surrogate=True")
    if generic and clifford_frame:
        raise ValueError("generic symbolic actions cannot use a Clifford frame")
    algebra = compile_basis(basis)
    if surrogate:
        validate_symbolic(algebra)
    if clifford_frame:
        if analyze_rotation(algebra) is None:
            raise ValueError(
                "this basis needs a real two-branch XOR rotation for tableau compilation"
            )
        if not supports_frame(algebra):
            raise ValueError("this basis does not declare the clifford_frame capability")
    key = basis, stable_digest(algebra), surrogate, clifford_frame, generic
    if key not in _modules:
        from propaq.compiler.runtime import make_module

        _modules[key] = make_module(
            basis, surrogate=surrogate, clifford_frame=clifford_frame, generic=generic
        )
    return _modules[key]
