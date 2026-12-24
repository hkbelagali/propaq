"""
Local qubit depolarization as a compiled policy.
"""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from propaq.bases.pauli import Pauli
from propaq.policies import CompiledNoise, PolicyTerm


@dataclass(frozen=True)
class DepolarizingNoise(CompiledNoise):
    r"""
    Apply independent qubit depolarization before each circuit layer.

    The single-qubit channel is
    \(\mathcal{E}_p(\rho)=(1-p)\rho+p I\operatorname{Tr}(\rho)/2\).
    In the Heisenberg picture, it multiplies a Pauli string of weight \(w\) by
    \((1-p)^w\). The identity does not change, also at \(p=1\). The model requires the
    Pauli basis.

    Args:
        probability: The replacement probability for each qubit and layer, in [0, 1].

    Raises:
        ValueError: If the probability is not finite or is outside [0, 1].
    """

    probability: float
    """
    The replacement probability for each qubit and layer.
    """
    required_basis: ClassVar[type[Pauli]] = Pauli
    """
    The only basis that the model accepts, which is `Pauli`.
    """

    def __post_init__(self) -> None:
        """
        Normalize and validate the channel probability.
        """
        probability = float(self.probability)
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("depolarizing probability must be finite and in [0, 1]")
        object.__setattr__(self, "probability", probability)

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the product of the local attenuation factors.

        Args:
            term: The term and layer data.
        """
        if term.weight == 0:
            return 1.0
        return (1.0 - self.probability) ** term.weight
