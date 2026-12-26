# `propaq.extrapolators`

Noise remains a limiting factor in quantum simulations on pre-fault tolerant quantum computers. One of the strategies to mitigate the effect of noise is zero-noise extrapolation, where the noise level is systematically varied through circuit folding, and the resulting expectation values are fitted to estimate the zero-noise limit. 

propaq generalizes this idea to its truncation/noise framework, which are treated similarly to noise in the sense that their controlling parameters can be systematically varied to perform extrapolation and estimate the zero-noise or zero-cutoff limits. propaq natively supports zero-noise and zero-cutoff extrapolation through the following classes. See the [extrapolation guide](../guides/extrapolation.md).

## Zero-noise extrapolation

::: propaq.extrapolators.ZeroNoiseExtrapolator
    options:
      heading_level: 3

::: propaq.extrapolators.ZNEResult
    options:
      heading_level: 3

## Zero-cutoff extrapolation

::: propaq.extrapolators.ZeroCutoffExtrapolator
    options:
      heading_level: 3
      members:
        - fitting_fn
        - cutoff_values
        - run
        - truncator_cls
        - build_truncator

::: propaq.extrapolators.WeightCutoffExtrapolator
    options:
      heading_level: 3

::: propaq.extrapolators.CoefficientCutoffExtrapolator
    options:
      heading_level: 3

::: propaq.extrapolators.ZCEResult
    options:
      heading_level: 3
