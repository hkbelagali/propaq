"""
Target-aware bit permutation policy and exact mask arithmetic.
"""

from __future__ import annotations

import ctypes
import random
from unittest.mock import patch

import pytest
from llvmlite import binding, ir

from propaq.compiler.codegen.jit import jit_compile
from propaq.compiler.codegen.llvm import _Emitter


@pytest.mark.parametrize("cpu", ["znver1", "znver2", "znver3", "haswell"])
def test_bit_permutations_select_target_path_and_preserve_bits(cpu: str) -> None:
    """
    Validate packed masks against an independent bit-by-bit reference.
    """
    module = ir.Module(name="bit_permutation_policy")
    module.triple = binding.get_default_triple()
    with patch.object(binding, "get_host_cpu_name", return_value=cpu):
        emitter = _Emitter(module, 32, 64, 1, 1)
    native = (
        module.triple.startswith("x86_64")
        and binding.get_host_cpu_features().get("bmi2")
        and cpu not in {"znver1", "znver2"}
    )
    assert (emitter.pext is not None) == bool(native)
    assert (emitter.pdep is not None) == bool(native)
    for name in ("compact", "spread"):
        function = ir.Function(module, ir.FunctionType(ir.IntType(64), [ir.IntType(64)]), name=name)
        builder = ir.IRBuilder(function.append_basic_block("entry"))
        operation = emitter._compact_even if name == "compact" else emitter._spread_even
        builder.ret(operation(builder, function.args[0]))
    compiled = jit_compile(str(module))
    callable_type = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_uint64)
    compact = callable_type(compiled.engine.get_function_address("compact"))
    spread = callable_type(compiled.engine.get_function_address("spread"))
    generator = random.Random(9342)
    for value in [
        0,
        (1 << 64) - 1,
        *(1 << bit for bit in range(64)),
        *(generator.getrandbits(64) for _ in range(100)),
    ]:
        expected_compact = sum(((value >> (2 * bit)) & 1) << bit for bit in range(32))
        expected_spread = sum(((value >> bit) & 1) << (2 * bit) for bit in range(32))
        assert compact(value) == expected_compact
        assert spread(value) == expected_spread
