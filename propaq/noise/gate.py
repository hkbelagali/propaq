"""
The base class for noise models with Python hooks.
"""

from propaq._rust_core import GateNoiseModel as _RustGateNoiseModel
from propaq.noise.base import NoiseModel


class GateNoiseModel(_RustGateNoiseModel):
    """
    A noise model with a Python hook.

    Define `damping_factor` or `damping_factor_term` in a subclass. The protocols
    [`WeightDampingNoise`][propaq.noise.base.WeightDampingNoise] and
    [`KeyDampingNoise`][propaq.noise.base.KeyDampingNoise] give the signatures. The engine
    calls the hook in Python, so a `CompiledNoise` definition is usually faster. The
    [noise guide](../guides/noise.md) compares the options.
    """


NoiseModel.register(GateNoiseModel)
