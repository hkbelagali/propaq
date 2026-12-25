"""
Noise models for numerical and surrogate propagation.
"""

from propaq._rust_core import CompiledNoisePolicy as _CompiledNoisePolicy
from propaq.policies import CompiledNoise as CompiledNoise

from .base import KeyDampingNoise as KeyDampingNoise
from .base import LayerDampingNoise as LayerDampingNoise
from .base import NoiseModel as NoiseModel
from .base import WeightDampingNoise as WeightDampingNoise
from .basis import BasisNoise as BasisNoise
from .depolarizing import DepolarizingNoise as DepolarizingNoise
from .gate import GateNoiseModel as GateNoiseModel
from .uniform import UniformNoiseModel as UniformNoiseModel

__all__ = [
    "BasisNoise",
    "DepolarizingNoise",
    "KeyDampingNoise",
    "LayerDampingNoise",
    "NoiseModel",
    "WeightDampingNoise",
    "GateNoiseModel",
    "CompiledNoise",
    "UniformNoiseModel",
]

NoiseModel.register(_CompiledNoisePolicy)
