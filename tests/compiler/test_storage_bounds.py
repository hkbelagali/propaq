"""
Weight bounds follow weight geometry rather than basis names.
"""

from propaq import Majorana, Pauli
from propaq.compiler.passes.storage import weight_bounded_by_units
from tests.basis_examples import Weyl


class BitWeight(Pauli):
    def weight(self):
        return self.bits.count()


class TwiceBitWeight(Pauli):
    def weight(self):
        return 2 * self.bits.count()


class DoubleLoopWeight(Pauli):
    def weight(self):
        result = 0
        for index in range(self.n_units):
            result = result + 2
        return result


def test_weight_bound_proof_handles_basis_masks_and_structured_loops():
    assert weight_bounded_by_units(Pauli.ir())
    assert weight_bounded_by_units(Majorana.ir())
    assert weight_bounded_by_units(Weyl.ir())
    assert not weight_bounded_by_units(BitWeight.ir())
    assert not weight_bounded_by_units(TwiceBitWeight.ir())
    assert not weight_bounded_by_units(DoubleLoopWeight.ir())
