"""
Compile LLVM IR text to retained native code with the project optimization pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_OPTIMIZATION_LEVEL = 3


@dataclass(frozen=True)
class JitModule:
    """
    Own the llvmlite objects that keep generated machine code alive.

    The machine code stays valid only while this record, or a tuple that holds its three
    members, stays reachable.

    Attributes:
        engine: MCJIT execution engine that owns the machine code.
        module_ref: Optimized and verified LLVM module added to the engine.
        target_machine: Target machine for the host CPU.
    """

    engine: Any
    module_ref: Any
    target_machine: Any


def jit_compile(llvm_ir: str) -> JitModule:
    """
    Optimize LLVM IR for the host CPU and finalize it in an MCJIT engine.

    The pipeline runs at optimization level 3 with the host CPU name and features. It
    verifies the module before and after optimization.

    Args:
        llvm_ir: Textual LLVM IR of one module.

    Returns:
        The engine, module, and target machine. Keep them reachable to keep the code valid.

    Raises:
        RuntimeError: If LLVM rejects the module during parsing or verification.
    """
    from llvmlite import binding

    binding.initialize_native_target()
    binding.initialize_native_asmprinter()
    target = binding.Target.from_default_triple()
    target_machine = target.create_target_machine(
        cpu=binding.get_host_cpu_name(),
        features=binding.get_host_cpu_features().flatten(),
        opt=_OPTIMIZATION_LEVEL,
    )
    module_ref = binding.parse_assembly(llvm_ir)
    module_ref.verify()
    pass_builder = binding.create_pass_builder(
        target_machine,
        binding.create_pipeline_tuning_options(speed_level=_OPTIMIZATION_LEVEL),
    )
    pass_builder.getModulePassManager().run(module_ref, pass_builder)
    module_ref.verify()
    backing = binding.parse_assembly("")
    engine = binding.create_mcjit_compiler(backing, target_machine)
    engine.add_module(module_ref)
    engine.finalize_object()
    return JitModule(engine, module_ref, target_machine)
