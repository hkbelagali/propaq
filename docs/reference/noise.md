# `propaq.noise`

Built-in and compiled noise models.

See the [noise guide](../guides/noise.md) and [compiled policy guide](../guides/compiled-policies.md).

::: propaq.noise
    options:
      members:
        - BasisNoise
        - UniformNoiseModel
        - DepolarizingNoise
        - GateNoiseModel
        - CompiledNoise

::: propaq.noise.base.NoiseModel
    options:
      heading_level: 3

## Policy definitions

::: propaq.policies
    options:
      members:
        - CompiledNoise
        - PolicyTerm
        - PolicyCounter
        - u64
        - splitmix64
