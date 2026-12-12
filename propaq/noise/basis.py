"""Noise actions defined in a compiled basis."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class BasisNoise:
    """Apply the basis's noise(term, strength) program once per layer."""

    strength: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "strength", float(self.strength))
        if not isfinite(self.strength):
            raise ValueError("noise action strength must be finite")
