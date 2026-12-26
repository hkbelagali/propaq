"""
Compiled truncation definitions, including full-width seeded selection.
"""

from propaq.bases.pauli import Pauli
from propaq.bits import BitMask
from propaq.math import exp
from propaq.policies import CompiledTruncator, PolicyTerm, splitmix64, u64


class WeightCutoff(CompiledTruncator):
    """
    Keep terms up to a selected basis weight.
    """

    def __init__(self, max_weight: int) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.max_weight = max_weight

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """
        Return whether the term satisfies this rule.
        """
        return term.weight <= self.max_weight


class JointScoreCutoff(CompiledTruncator):
    """
    Apply one threshold to weight and coefficient magnitude.
    """

    def __init__(self, threshold: float, alpha: float) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.threshold = threshold
        self.alpha = alpha

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """
        Return whether the term satisfies this rule.
        """
        score = magnitude * exp(-self.alpha * term.weight)
        return score >= self.threshold


class MaskedSupportCutoff(CompiledTruncator):
    """
    Penalize support outside the selected Pauli region.
    """

    def __init__(self, threshold: float, alpha: float, n_units: int) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        selected_units = (35,)
        mask_value = sum(1 << (2 * unit) for unit in selected_units)
        self.threshold = threshold
        self.alpha = alpha
        self.mask = BitMask(mask_value, n_bits=2 * n_units)

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """
        Return whether the term satisfies this rule.
        """
        support = term.key | (term.key >> 1)
        outside_units = (support & ~self.mask).count()
        score = magnitude * exp(-self.alpha * outside_units)
        return score >= self.threshold


class SeededKeyThinning(CompiledTruncator):
    """
    Select keys deterministically using a seed and coefficient magnitude.
    """

    def __init__(self, threshold: float, seed: int) -> None:
        """
        Bind the parameters used by the compiled method.
        """
        self.threshold = threshold
        self.seed = u64(seed)

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """
        Return whether the term satisfies this rule.
        """
        value = self.seed
        for index in range(term.word_count):
            value = splitmix64(value ^ term.words[index])
        value = splitmix64(value)
        probability = magnitude / self.threshold
        if probability >= 1.0:
            return True
        sample = float(value >> 11) * 2.0**-53
        return sample < probability


def main() -> None:
    """
    Compile the examples and check their numerical results.
    """
    n_units = 40
    key_words = [u64(1), u64(1 << 6)]

    weight = WeightCutoff(2).compile(Pauli, n_units)
    assert weight.keep_term(key_words, 2, 0.01)
    assert not weight.keep_term(key_words, 3, 0.01)

    joint = JointScoreCutoff(0.1, 0.2).compile(Pauli, n_units)
    assert joint.keep_term(key_words, 2, 1.0)
    assert not joint.keep_term(key_words, 2, 0.01)

    support = MaskedSupportCutoff(0.2, 0.5, n_units).compile(Pauli, n_units)
    assert support.keep_term(key_words, 2, 1.0)
    assert not support.keep_term(key_words, 2, 0.01)

    thinning = SeededKeyThinning(threshold=0.5, seed=17).compile(Pauli, n_units)
    first = thinning.keep_term(key_words, 2, 0.1)
    second = thinning.keep_term(key_words, 2, 0.1)
    assert first is second
    print("Compiled truncation examples passed")


if __name__ == "__main__":
    main()
