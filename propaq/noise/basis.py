"""
Noise actions that a compiled basis defines.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class BasisNoise:
    """
    Apply the `noise` method of the basis once for each layer.

    The basis must define `noise(self, strength)`. The method can return an expansion,
    so the noise can mix terms.
    """

    strength: float
    """
    The strength that the engine passes to the `noise` method.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "strength", float(self.strength))
        if not isfinite(self.strength):
            raise ValueError("noise action strength must be finite")
