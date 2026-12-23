"""
Boundary checks for numeric gate preparation.
"""

from __future__ import annotations

import ctypes

from propaq import Pauli
from propaq.compiler.codegen.abi import RUNTIME_API_FIELDS


def test_empty_batch_does_not_read_an_angle_handle() -> None:
    """
    Check that an empty action does not access a row-local runtime handle.
    """
    program = Pauli.compile().program(2)
    reads = []
    component_type = ctypes.CFUNCTYPE(
        ctypes.c_double, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    )

    @component_type
    def component(context: int, scalar: int, part: int) -> float:
        reads.append((scalar, part))
        return 0.0

    api = (ctypes.c_void_p * len(RUNTIME_API_FIELDS))()
    api[10] = ctypes.cast(component, ctypes.c_void_p).value
    key = (ctypes.c_uint64 * program.word_count)()
    action_type = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    action = action_type(program.action_address)
    for kind in range(4):
        assert action(key, 0, key, 12345, 1.0, 0.0, kind, api, None) == 0
    assert reads == []
