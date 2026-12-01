"""Storage bounds follow weight geometry rather than basis names."""

from propaq import Dirac, Majorana, Pauli
from propaq.compiler.passes.storage import positions_per_weight


class BitWeight(Pauli):
    def weight(self):
        return self.bits.count()


def test_position_bounds_only_follow_proven_weight_functions():
    assert positions_per_weight(Pauli.ir()) == 2
    assert positions_per_weight(BitWeight.ir()) == 1
    assert positions_per_weight(Majorana.ir()) is None
    assert positions_per_weight(Dirac.ir()) is None
    for bits in range(256):
        term = Pauli(bits, n_units=4)
        assert bits.bit_count() <= 2 * term.weight()
