"""
The uniform noise model.
"""

from propaq._rust_core import UniformNoiseModel as _RustUniformNoiseModel
from propaq.noise.base import NoiseModel


class UniformNoiseModel(_RustUniformNoiseModel):
    r"""
    Exponential damping by term weight.

    The model multiplies a term of weight \(w\) by \(\exp(-\gamma w)\), where \(\gamma\)
    is the damping rate. The active basis defines the weight.
    """

    pass


NoiseModel.register(UniformNoiseModel)
