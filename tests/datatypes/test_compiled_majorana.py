"""
Native Majorana term operations against independent algebra references.
"""

import itertools
import random

import numpy as np
import pytest

from propaq import Majorana
from propaq.datatypes import MajoranaMonomial


def reference_product(left, right, n_modes):
    modes = [i for i in range(n_modes) if (left >> i) & 1]
    second = [i for i in range(n_modes) if (right >> i) & 1]
    phase = (len(modes) // 2) % 2 + (len(second) // 2) % 2
    for mode in second:
        phase += 2 * sum(value > mode for value in modes)
        if mode in modes:
            modes.remove(mode)
        else:
            modes.append(mode)
            modes.sort()
    phase -= (len(modes) // 2) % 2
    return 1j ** (phase % 4), sum(1 << mode for mode in modes)


def test_compiled_native_majorana_against_four_site_reference():
    terms = [MajoranaMonomial(bits, n_modes=8) for bits in range(256)]
    for left, right in itertools.product(range(256), repeat=2):
        expected_phase, expected_key = reference_product(left, right, 8)
        phase, result = terms[left] @ terms[right]
        assert phase == expected_phase
        assert result.modes == expected_key
        reverse_phase, _ = reference_product(right, left, 8)
        assert terms[left].commutes_with(terms[right]) == (phase == reverse_phase)


def test_compiled_native_majorana_against_three_site_matrices():
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    gamma = []
    for mode in range(6):
        matrix = np.ones((1, 1), dtype=complex)
        for site in reversed(range(3)):
            local = z if site < mode // 2 else identity
            if site == mode // 2:
                local = y if mode % 2 else x
            matrix = np.kron(matrix, local)
        gamma.append(matrix)
    matrices = []
    for bits in range(64):
        matrix = (1j ** ((bits.bit_count() // 2) % 2)) * np.eye(8, dtype=complex)
        for mode in range(6):
            if (bits >> mode) & 1:
                matrix = matrix @ gamma[mode]
        matrices.append(matrix)
        term = MajoranaMonomial(bits, n_modes=6)
        for state in range(8):
            assert term.trace_with_diag_state(state) == matrix[state, state]
    for left, right in itertools.product(range(64), repeat=2):
        phase, result = MajoranaMonomial(left, 6) @ MajoranaMonomial(right, 6)
        np.testing.assert_array_equal(
            phase * matrices[result.modes], matrices[left] @ matrices[right]
        )


@pytest.mark.parametrize("n_modes", [0, 2, 64, 66, 130, 192, 194, 258])
def test_compiled_native_majorana_across_key_widths(n_modes):
    left = sum(1 << i for i in (0, 63, 64, 129, 191, 256) if i < n_modes)
    right = sum(1 << i for i in (1, 63, 65, 128, 193, 257) if i < n_modes)
    a = MajoranaMonomial(left, n_modes)
    b = MajoranaMonomial(right, n_modes)
    phase, result = a @ b
    expected_phase, expected_key = reference_product(left, right, n_modes)
    assert phase == expected_phase
    assert result.modes == expected_key
    assert a.resulting_weight(b) == result.weight
    assert a.commutes_with(b) == (phase == reference_product(right, left, n_modes)[0])
    assert MajoranaMonomial(0, n_modes).trace_with_diag_state(0) == 1
    if n_modes:
        pair = MajoranaMonomial(3 << (n_modes - 2), n_modes)
        assert pair.trace_with_diag_state(0) == -1
        assert pair.trace_with_diag_state(1 << (n_modes // 2 - 1)) == 1


def test_compiled_majorana_product_preserves_cached_storage_metadata():
    rng = random.Random(25138)
    for n_units in (4, 33, 65, 128):
        term = MajoranaMonomial(rng.getrandbits(2 * n_units), 2 * n_units)
        for _ in range(200):
            generator = MajoranaMonomial(rng.getrandbits(2 * n_units), 2 * n_units)
            _, term = generator @ term
            assert term.weight == Majorana(term.modes, n_units=n_units).weight()
            paired = all(((term.modes >> (2 * site)) & 3) in (0, 3) for site in range(n_units))
            assert term.is_number_preserving == paired


def test_compiled_majorana_rejects_mixed_sizes():
    a = MajoranaMonomial(1, 2)
    b = MajoranaMonomial(2, 4)
    for operation in (lambda: a @ b, lambda: a.commutes_with(b), lambda: a.resulting_weight(b)):
        with pytest.raises(ValueError, match="same n_modes"):
            operation()
