"""
Unsupported piecewise coefficients fail before native compilation.
"""

import pytest

from propaq import Dirac, Pauli
from propaq.compiler import BasisCompileError
from propaq.compiler.passes.symbolic import validate_symbolic


class ConditionalCoefficient(Pauli):
    def conjugate(self, generator, angle):
        return (angle > 0) * self


class IndependentCoefficient(Pauli):
    def conjugate(self, generator, angle):
        return (self.bits.count() > 0) * angle * self


class ConditionalHelperReturn(Pauli):
    def helper(self, angle):
        if self.bits.any():
            return angle
        return 0.0

    def conjugate(self, generator, angle):
        if self.helper(angle) > 0:
            return self
        return 0 * self


def test_angle_comparisons_cannot_hide_in_scalar_coefficients():
    with pytest.raises(BasisCompileError, match="boolean scalar coefficients"):
        ConditionalCoefficient.compile(surrogate=True)
    validate_symbolic(IndependentCoefficient.ir())


def test_helper_early_return_dependencies_cannot_control_flow():
    with pytest.raises(BasisCompileError, match="symbolic angles cannot determine control flow"):
        validate_symbolic(ConditionalHelperReturn.ir())


def test_dirac_symbolic_expansion_products_have_valid_dependencies():
    validate_symbolic(Dirac.ir())
