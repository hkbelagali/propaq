"""Local qubit depolarization expressed as an LLVM-compiled policy."""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from propaq.bases.pauli import Pauli
from propaq.policies import CompiledNoise, PolicyTerm


@dataclass(frozen=True)
class DepolarizingNoise(CompiledNoise):
    r"""Apply independent qubit depolarization before each circuit layer.

    The single-qubit channel is
    \(\mathcal{E}_p(\rho)=(1-p)\rho+p I\operatorname{Tr}(\rho)/2\).
    Its Heisenberg action multiplies a Pauli string of weight \(w\) by
    \((1-p)^w\). The identity is unchanged, including at \(p=1\).
    The model compiles through xDSL and LLVM and requires the Pauli basis.

    Args:
        probability: Replacement probability per qubit and layer, in [0, 1].

    Raises:
        ValueError: If the probability is nonfinite or outside [0, 1].
    """

    probability: float
    required_basis: ClassVar[type[Pauli]] = Pauli

    def __post_init__(self) -> None:
        """Normalize and validate the channel probability."""
        probability = float(self.probability)
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("depolarizing probability must be finite and in [0, 1]")
        object.__setattr__(self, "probability", probability)

    def factor(self, term: PolicyTerm) -> float:
        """Return the product of the local attenuation factors."""
        if term.weight == 0:
            return 1.0
        return (1.0 - self.probability) ** term.weight
