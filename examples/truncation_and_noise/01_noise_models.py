"""
Compiled noise definitions for several policy inputs.
"""

from propaq.bases.pauli import Pauli
from propaq.bits import BitMask
from propaq.math import exp
from propaq.policies import CompiledNoise, PolicyCounter, PolicyTerm, u64


class UniformNoise(CompiledNoise):
    """
    Scale coefficients by an exponential of their weight.
    """

    def __init__(self, rate: float) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.rate = rate

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the coefficient factor for this term and context.
        """
        return exp(-self.rate * term.weight)


class ThermalNoise(CompiledNoise):
    """
    Apply a stretched exponential factor.
    """

    def __init__(self, rate: float, power: float) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.rate = rate
        self.power = power

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the coefficient factor for this term and context.
        """
        return exp(-((self.rate * term.weight) ** self.power))


class MaskedSupportNoise(CompiledNoise):
    """
    Count occupied Pauli units in the selected region.
    """

    def __init__(self, rate: float, n_units: int) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        selected_units = (0, 35)
        mask_value = sum(1 << (2 * unit) for unit in selected_units)
        self.rate = rate
        self.mask = BitMask(mask_value, n_bits=2 * n_units)

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the coefficient factor for this term and context.
        """
        support = term.key | (term.key >> 1)
        selected_units = (support & self.mask).count()
        return exp(-self.rate * selected_units)


class LayerNoise(CompiledNoise):
    """
    Increase damping with circuit depth.
    """

    def __init__(self, rate: float, slope: float) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.rate = rate
        self.slope = slope

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the coefficient factor for this term and context.
        """
        depth = 0.0
        if term.n_layers > 0:
            depth = float(term.layer_index) / float(term.n_layers)
        return exp(-self.rate * term.weight * (1.0 + self.slope * depth))


class DriftingNoise(CompiledNoise):
    """
    Advance an explicit counter during weight-table preparation.
    """

    evaluation_scope = "weight_table"

    def __init__(self, rate: float, drift: float) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.rate = rate
        self.drift = drift
        self.counter = PolicyCounter(initial=0)

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the coefficient factor for this term and context.
        """
        call_index = self.counter.next_u64()
        return exp(-self.rate * term.weight * (1.0 + self.drift * float(call_index)))


def main() -> None:
    """
    Compile the examples and check their numerical results.
    """
    n_units = 40
    key_words = [u64(1), u64(1 << 6)]

    uniform = UniformNoise(0.1).compile(Pauli, n_units)
    assert abs(uniform.factor_term(key_words, 2) - exp(-0.2)) < 1e-12

    thermal = ThermalNoise(0.1, 2.0).compile(Pauli, n_units)
    assert abs(thermal.factor_term(key_words, 2) - exp(-0.04)) < 1e-12

    masked = MaskedSupportNoise(0.2, n_units).compile(Pauli, n_units)
    assert abs(masked.factor_term(key_words, 2) - exp(-0.4)) < 1e-12

    layered = LayerNoise(0.1, 2.0).compile(Pauli, n_units)
    early = layered.factor_term(key_words, 2, layer=0, n_layers=4)
    late = layered.factor_term(key_words, 2, layer=3, n_layers=4)
    assert early > late

    drifting = DriftingNoise(0.1, 0.5).compile(Pauli, n_units)
    state_before = drifting.state_values()
    assert state_before == [0]
    assert drifting.factor_term(key_words, 2) >= 0.0
    assert drifting.state_values() == [1]
    print("Compiled noise examples passed")


if __name__ == "__main__":
    main()
