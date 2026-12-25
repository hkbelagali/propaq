"""
Deferred frames follow the basis's declared rotation convention.
"""

import math

import pytest

from propaq import Circuit, Parameter, Pauli, Propagator, Rotation, SurrogatePropagator
from propaq.math import cos, sin


class Reversed(Pauli):
    clifford_frame = True
    coefficient_dtype = "float64"

    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) + 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)


def test_numeric_and_symbolic_frames_follow_the_action_sign():
    x, y = Reversed(1, n_units=1), Reversed(3, n_units=1)
    circuit = Circuit([Rotation(x, Parameter(0)), Rotation(y, math.pi / 2)])
    model = SurrogatePropagator(basis=Reversed, n_threads=1).build(x, circuit)
    for dtype in ("float64", "complex128"):
        numerical = Propagator(
            basis=Reversed, dtype=dtype, clifford_frame=True, n_threads=1, pin_threads=False
        )
        for angle in (0, 0.37, 0.9):
            expected = -math.cos(angle)
            result = numerical.expectation_value(x, circuit.bind([angle]))
            assert result.expectation_value == pytest.approx(expected)
            assert max(result.n_terms) <= 2
            assert model.evaluate([angle]) == pytest.approx(expected)
