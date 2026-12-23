"""
Kraus products compile for a basis with contraction-valued multiplication.
"""

import numpy as np
import pytest

from propaq import BasisNoise, BitMask, Circuit, Dirac, Expansion, Propagator
from propaq.math import sqrt


class Gain(Dirac):
    def noise(self, strength):
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        density = self.with_bits(BitMask(3, n_bits=self.n_bits))
        creation = self.with_bits(BitMask(1, n_bits=self.n_bits))
        annihilation = self.with_bits(BitMask(2, n_bits=self.n_bits))
        root = sqrt(1 - strength)
        diagonal = root * identity + (1 - root) * density
        return diagonal.product(self).product(diagonal) + strength * annihilation.product(
            self
        ).product(creation)


def matrix(term):
    result = np.zeros((2**term.n_units,) * 2, dtype=complex)
    operations = [
        (site, creation)
        for site in range(term.n_units)
        for creation, offset in ((True, 0), (False, 1))
        if (term.bits.value >> (2 * site + offset)) & 1
    ]
    for state in range(2**term.n_units):
        output, coefficient = state, 1
        for site, creation in reversed(operations):
            if bool(output & (1 << site)) == creation:
                coefficient = 0
                break
            coefficient *= (-1) ** (output & ((1 << site) - 1)).bit_count()
            output ^= 1 << site
        result[output, state] = coefficient
    return result


@pytest.mark.parametrize("strength", [0, 0.3, 1])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("threads", [1, 4])
def test_dirac_channel_against_fock_space_kraus(strength, dtype, threads):
    prop = Propagator(
        basis=Gain, noise=BasisNoise(strength), dtype=dtype, n_threads=threads, pin_threads=False
    )
    coefficient = 0.2 + 0.3j if dtype == "complex128" else 1
    for n in (1, 2):
        operators = [
            np.kron(np.eye(2 ** (n - 1)), local)
            for local in (
                np.diag([np.sqrt(1 - strength), 1]),
                np.array([[0, 0], [np.sqrt(strength), 0]]),
            )
        ]
        for bits in range(4**n):
            term = Gain(bits, n_units=n)
            result = prop.propagate(coefficient * term, Circuit([[]]))
            expected = coefficient * sum(op.conj().T @ matrix(term) @ op for op in operators)
            actual = sum(
                (c * matrix(t) for t, c in Expansion(result).items()),
                np.zeros((2**n,) * 2, dtype=complex),
            )
            assert np.allclose(actual, expected, atol=2e-12, rtol=0)
