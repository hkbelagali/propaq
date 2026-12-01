"""Unsupported piecewise coefficients fail before native compilation."""

import pytest

from propaq import Pauli
from propaq.compiler import BasisCompileError
from propaq.compiler.codegen.symbolic import validate_symbolic


class ConditionalCoefficient(Pauli):
    def conjugate(self, generator, angle):
        return (angle > 0) * self


class IndependentCoefficient(Pauli):
    def conjugate(self, generator, angle):
        return (self.bits.count() > 0) * angle * self


def test_angle_comparisons_cannot_hide_in_scalar_coefficients():
    with pytest.raises(BasisCompileError, match="boolean scalar coefficients"):
        ConditionalCoefficient.compile(surrogate=True)
    validate_symbolic(IndependentCoefficient.ir())
