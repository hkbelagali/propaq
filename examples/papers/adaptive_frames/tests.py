"""Checks for native numeric buffers and adaptive local frames."""

import ctypes

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import Expansion, Pauli

from .buffer_compiler import BufferKernel, BufferProgram, FloatBuffer, compile_buffer_program
from .kernels import compile_kernels
from .model import (
    FrameExpansion,
    LocalRotation,
    ReferenceFrameExpansion,
)
from .replicate import exact_coefficients, ising_step, squared_error


class _Descriptor(ctypes.Structure):
    _fields_ = [
        ("pointer", ctypes.POINTER(ctypes.c_double)),
        ("length", ctypes.c_int64),
        ("writable", ctypes.c_int64),
    ]


def _invoke(
    program: BufferProgram,
    name: str,
    buffers: list[np.ndarray],
    writable: list[bool],
    count: int = 0,
) -> int:
    descriptors = (_Descriptor * len(buffers))(
        *(
            _Descriptor(array.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), array.size, flag)
            for array, flag in zip(buffers, writable, strict=True)
        )
    )
    function = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(_Descriptor), ctypes.c_int64)(
        program.addresses[name]
    )
    return function(descriptors, count)


def _copy(source: FloatBuffer, target: FloatBuffer, count: int) -> int:
    for row in range(count):
        target.store(row, source[row])
    return 0


def test_buffer_bounds_and_input_ownership() -> None:
    """Reject oversized reads and writes through a read-only descriptor."""
    program = compile_buffer_program({"_copy": BufferKernel(_copy, buffers=2, counted=True)})
    source = np.array([2.0, 3.0])
    target = np.zeros(3)
    assert _invoke(program, "_copy", [source, target], [False, True], 2) == 0
    np.testing.assert_array_equal(target, [2.0, 3.0, 0.0])
    assert _invoke(program, "_copy", [source, target], [False, True], 3) == 1
    assert _invoke(program, "_copy", [source, target], [False, False], 1) == 1


def test_gram_reduction_including_empty_input() -> None:
    """Compare compiled reductions with direct matrix multiplication."""
    program = compile_kernels()
    blocks = np.random.default_rng(8).normal(size=(5, 16))
    gram = np.zeros((16, 16))
    assert _invoke(program, "gram", [blocks, gram], [False, True], 5) == 0
    np.testing.assert_allclose(gram, blocks.T @ blocks, atol=1e-12, rtol=0)
    assert _invoke(program, "gram", [np.empty(0), gram], [False, True], 0) == 0
    np.testing.assert_array_equal(gram, np.zeros((16, 16)))


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_compiled_eigenframe(rank: int) -> None:
    """Check proper axes and diagonal polarization for empty and occupied blocks."""
    program = compile_kernels()
    factor = np.random.default_rng(18).normal(size=(3, rank))
    polarization = factor @ factor.T
    previous = np.eye(4)
    output = np.zeros((4, 4))
    work = np.zeros(18)
    assert (
        _invoke(
            program,
            "eigenframe",
            [polarization, previous, output, work],
            [False, False, True, True],
        )
        == 0
    )
    np.testing.assert_allclose(output.T @ output, np.eye(4), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.det(output[1:, 1:]), 1.0, atol=1e-12, rtol=0)
    diagonal = output[1:, 1:].T @ polarization @ output[1:, 1:]
    np.testing.assert_allclose(diagonal, np.diag(np.diag(diagonal)), atol=1e-12, rtol=0)
    assert diagonal[1, 1] >= max(diagonal[0, 0], diagonal[2, 2]) - 1e-12


@pytest.mark.parametrize("adapt", [False, True])
def test_full_native_trajectory_against_dense_and_reference(adapt: bool) -> None:
    """Compare complete native trajectories with independent matrix exponentials."""
    observable = Expansion({Pauli(2, n_units=3): 0.8, Pauli(16, n_units=3): -0.3})
    gates = [
        LocalRotation((0, 1), 5, 0.31),
        LocalRotation((1, 2), 10, -0.24),
        LocalRotation((2, 0), 3, 0.17),
    ] * 2
    exact = ReferenceFrameExpansion(observable).dense()
    for gate in reversed(gates):
        generator = ReferenceFrameExpansion(Expansion(gate.global_rotation(3).generator)).dense()
        unitary = expm(-0.5j * gate.angle * generator)
        exact = unitary.conj().T @ exact @ unitary
    state = FrameExpansion(observable)
    state.propagate(gates, budget=None, adapt=adapt)
    np.testing.assert_allclose(state.dense(), exact, atol=1e-10, rtol=0)
    reference = ReferenceFrameExpansion(observable)
    for gate in reversed(gates):
        reference.step(gate, budget=None, adapt=adapt)
    np.testing.assert_allclose(state.dense(), reference.dense(), atol=1e-10, rtol=0)
    state = FrameExpansion(observable)
    state.propagate(gates, budget=3, adapt=adapt)
    error = np.linalg.norm(state.dense() - exact, ord="fro") / np.sqrt(8)
    assert state.term_count <= 3
    assert error <= state.discarded_bound + 1e-10
    vectors = [[0.0, 0.0, 1.0]] * 3
    np.testing.assert_allclose(
        state.product_expectation(vectors), state.dense()[0, 0].real, atol=1e-12
    )


def test_multiword_native_keys_and_failed_gate_preserves_state() -> None:
    """Keep sites across word boundaries and reject invalid gates before mutation."""
    state = FrameExpansion(Pauli(2 << 64, n_units=34))
    state.propagate([LocalRotation((32, 33), 1, 0.3)], budget=None)
    vectors = [[0.0, 0.0, 1.0]] * 34
    np.testing.assert_allclose(state.product_expectation(vectors), np.cos(0.3), atol=1e-12)
    value = state.product_expectation(vectors)
    with pytest.raises(ValueError):
        state.step(LocalRotation((0, 1), 1, 0.2), budget=0)
    assert state.product_expectation(vectors) == value


def test_numeric_kernel_failure_preserves_sparse_state() -> None:
    """Reject Gram overflow without committing the gate or its frames."""
    state = FrameExpansion(Expansion({Pauli(2, n_units=2): 1e308}))
    before = state._native.snapshot()
    with pytest.raises(RuntimeError, match="nonfinite"):
        state.step(LocalRotation((0, 1), 1, 0.3), budget=None)
    assert state._native.snapshot() == before


def test_paper_bond_circuit_and_coefficient_reference() -> None:
    """Validate the paper's full bond gates against an independent dense operator."""
    gates = ising_step(4, 1.0, 0.05) * 3
    exact = exact_coefficients(4, 2, gates)
    state = FrameExpansion(Pauli(2 << 4, n_units=4))
    state.propagate(gates, budget=None)
    assert squared_error(state, exact) < 1e-20
    independent = ReferenceFrameExpansion(Pauli(2 << 4, n_units=4))
    for gate in reversed(gates):
        independent.step(gate, budget=None)
    np.testing.assert_allclose(state.dense(), independent.dense(), atol=1e-11, rtol=0)
