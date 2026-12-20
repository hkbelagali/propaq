import itertools

import numpy as np
import pytest

from propaq.datatypes import PauliString


def X(qubit=0, n_qubits=1):
    return PauliString(1 << qubit, z=0, n_qubits=n_qubits)


def Z(qubit=0, n_qubits=1):
    return PauliString(0, z=(1 << qubit), n_qubits=n_qubits)


def Y(qubit=0, n_qubits=1):
    return PauliString(1 << qubit, z=(1 << qubit), n_qubits=n_qubits)


def I(qubit=0, n_qubits=1):
    return PauliString(0, z=0, n_qubits=n_qubits)


def test_xz_anticommute():
    x = X(n_qubits=1)
    z = Z(n_qubits=1)
    assert not x.commutes_with(z)


def test_xx_commute():
    x1 = X(n_qubits=1)
    x2 = X(n_qubits=1)
    assert x1.commutes_with(x2)


def test_xz_multiply():
    x = X(n_qubits=1)
    z = Z(n_qubits=1)
    phase, result = x @ z  # X @ Z = -iY
    assert phase == -1j
    assert result == Y(n_qubits=1)


@pytest.mark.parametrize(
    "a,b,expected_phase,expected_term",
    [
        (X(), X(), 1, I()),
        (Y(), Y(), 1, I()),
        (Z(), Z(), 1, I()),
        (X(), Y(), 1j, Z()),
        (Y(), X(), -1j, Z()),
        (Y(), Z(), 1j, X()),
        (Z(), Y(), -1j, X()),
        (Z(), X(), 1j, Y()),
        (X(), Z(), -1j, Y()),
    ],
)
def test_single_qubit_multiplication_table(a, b, expected_phase, expected_term):
    phase, result = a @ b
    assert phase == expected_phase
    assert result == expected_term


def test_associativity_up_to_phase():
    ops = [X(), Y(), Z()]
    for A in ops:
        for B in ops:
            for C in ops:
                _, r1 = A @ B
                _, r1 = r1 @ C
                _, r2 = B @ C
                _, r2 = A @ r2
                assert r1 == r2


def single_qubit_char_from_masks(x_mask, z_mask, bit):
    xb = (x_mask >> bit) & 1
    zb = (z_mask >> bit) & 1
    if xb == 0 and zb == 0:
        return "I"
    if xb == 1 and zb == 0:
        return "X"
    if xb == 0 and zb == 1:
        return "Z"
    return "Y"


SINGLE_QUBIT_MUL = {
    ("I", "I"): (1, "I"),
    ("X", "X"): (1, "I"),
    ("Y", "Y"): (1, "I"),
    ("Z", "Z"): (1, "I"),
    ("X", "Y"): (1j, "Z"),
    ("Y", "X"): (-1j, "Z"),
    ("Y", "Z"): (1j, "X"),
    ("Z", "Y"): (-1j, "X"),
    ("Z", "X"): (1j, "Y"),
    ("X", "Z"): (-1j, "Y"),
}


def test_multi_qubit_multiplication_masks_and_phase():
    p1 = PauliString(x=0b01, z=0b10, n_qubits=2)  # X on q0, Z on q1
    p2 = PauliString(x=0b10, z=0b01, n_qubits=2)  # X on q1, Z on q0

    phase, result = p1 @ p2

    # masks should XOR
    assert result.x == (p1.x ^ p2.x)
    assert result.z == (p1.z ^ p2.z)

    # compute expected phase by per-qubit multiplication
    expected_phase = 1
    for bit in range(2):
        a = single_qubit_char_from_masks(p1.x, p1.z, bit)
        b = single_qubit_char_from_masks(p2.x, p2.z, bit)
        ph, _ = SINGLE_QUBIT_MUL[(a, b)]
        expected_phase *= ph

    assert phase == expected_phase


def test_disjoint_qubits_commute():
    a = X(qubit=0, n_qubits=2)  # acts on q0
    b = Z(qubit=1, n_qubits=2)  # acts on q1
    assert a.commutes_with(b)


def test_overlapping_odd_parity_anticommute():
    a = X(qubit=0, n_qubits=1)
    b = Z(qubit=0, n_qubits=1)
    assert not a.commutes_with(b)


def test_weight_and_identity():
    identity = I(n_qubits=3)
    assert identity.weight == 0
    p = PauliString(x=0b101, z=0b010, n_qubits=3)  # nontrivial on 2 qubits
    assert p.weight == 3


def test_to_bytes_consistent_for_equal_terms():
    p1 = PauliString(x=0b11, z=0b00, n_qubits=2)
    p2 = PauliString(x=0b11, z=0b00, n_qubits=2)
    assert p1.to_bytes() == p2.to_bytes()


def test_multiply_result_equals_expected_term_ignoring_phase():
    a = X(n_qubits=1)
    b = Z(n_qubits=1)
    _, result = a @ b
    assert result == Y(n_qubits=1)


def test_compiled_native_terms_against_three_qubit_matrices():
    matrices = (
        np.eye(2, dtype=complex),
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.diag([1, -1]).astype(complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
    )
    terms = [PauliString(x, z, 3) for x, z in itertools.product(range(8), repeat=2)]

    def matrix(term):
        result = np.ones((1, 1), dtype=complex)
        for site in reversed(range(3)):
            label = ((term.x >> site) & 1) | (((term.z >> site) & 1) << 1)
            result = np.kron(result, matrices[label])
        return result

    dense = [matrix(term) for term in terms]
    for left, a in zip(terms, dense, strict=True):
        for state in range(8):
            assert left.trace_with_diag_state(state) == a[state, state]
        for right, b in zip(terms, dense, strict=True):
            phase, product = left @ right
            np.testing.assert_array_equal(phase * matrix(product), a @ b)
            assert left.commutes_with(right) == np.array_equal(a @ b, b @ a)
            assert product.weight == (product.x | product.z).bit_count()


@pytest.mark.parametrize("n_qubits", [0, 1, 32, 33, 65, 96, 97, 129])
def test_compiled_native_terms_across_key_widths(n_qubits):
    bit = (1 << (n_qubits - 1)) if n_qubits else 0
    x = PauliString(bit, 0, n_qubits)
    z = PauliString(0, bit, n_qubits)
    phase, product = x @ z
    assert phase == (-1j if bit else 1)
    assert product == PauliString(bit, bit, n_qubits)
    assert x.commutes_with(z) == (not bit)
    assert z.trace_with_diag_state(0) == 1
    assert z.trace_with_diag_state(bit) == (-1 if bit else 1)


@pytest.mark.parametrize("name", ["Pauli", "Majorana"])
def test_native_term_algebra_uses_the_shared_compiler(monkeypatch, name):
    from propaq import bases
    from propaq.compiler import build as compiler_build
    from propaq.datatypes import MajoranaMonomial

    original = compiler_build.build
    calls = []

    def recorded_build(basis, **options):
        calls.append(basis)
        return original(basis, **options)

    monkeypatch.setattr(compiler_build, "build", recorded_build)
    if name == "Pauli":
        assert X() @ Z() == (-1j, Y())
        assert not X().commutes_with(Z())
        assert Z().trace_with_diag_state(1) == -1
    else:
        assert (MajoranaMonomial(1, 2) @ MajoranaMonomial(2, 2))[0] == -1j
        assert not MajoranaMonomial(1, 2).commutes_with(MajoranaMonomial(2, 2))
        assert MajoranaMonomial(3, 2).trace_with_diag_state(0) == -1
    assert calls == [getattr(bases, name)] * 3


@pytest.mark.parametrize("name", ["Pauli", "Majorana"])
def test_native_term_algebra_propagates_compiler_errors(monkeypatch, name):
    from propaq.compiler import build as compiler_build
    from propaq.datatypes import MajoranaMonomial

    def failing_build(*args, **kwargs):
        raise RuntimeError("basis compilation failed")

    monkeypatch.setattr(compiler_build, "build", failing_build)
    a, b = (X(), Z()) if name == "Pauli" else (MajoranaMonomial(1, 2), MajoranaMonomial(2, 2))
    for operation in (
        lambda: a @ b,
        lambda: a.commutes_with(b),
        lambda: b.trace_with_diag_state(0),
    ):
        with pytest.raises(RuntimeError, match="basis compilation failed"):
            operation()


def test_native_term_algebra_rejects_mixed_sizes():
    with pytest.raises(ValueError, match="same n_qubits"):
        X(n_qubits=1) @ Z(n_qubits=2)
    with pytest.raises(ValueError, match="same n_qubits"):
        X(n_qubits=1).commutes_with(Z(n_qubits=2))
