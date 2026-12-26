# Extrapolation
Noise remains a limiting factor in quantum simulations on pre-fault tolerant quantum computers. One of the strategies to mitigate the effect of noise is zero-noise extrapolation, where the noise level is systematically varied through circuit folding, and the resulting expectation values are fitted to estimate the zero-noise limit. 

propaq generalizes this idea to its truncation/noise framework, which are treated similarly to noise in the sense that their controlling parameters can be systematically varied to perform extrapolation and estimate the zero-noise or zero-cutoff limits. propaq natively supports zero-noise and zero-cutoff extrapolation through the following classes.

## Zero-noise extrapolation

The default `ZeroNoiseExtrapolator` uses `UniformNoiseModel`. Its parameter
sets basis-weight damping. It is not a universal physical channel rate.
This example compares the fitted intercept with the analytical noiseless
value for a single rotation.

```python
import numpy as np
from propaq import Circuit, Expansion, Pauli, Propagator, Rotation
from propaq.extrapolators import ZeroNoiseExtrapolator
from propaq.noise import UniformNoiseModel


def linear(value, intercept, slope):
    """
    Return a linear fit on the selected sweep axis.
    """
    return intercept + slope * value


observable = Expansion({Pauli(2, n_units=1): 1.0})
circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.4)])
prop = Propagator(basis=Pauli, noise=UniformNoiseModel(0.01))
original_noise = prop.noise
zne = ZeroNoiseExtrapolator(linear, noise_values=[0.001, 0.002, 0.003, 0.004])
result = zne.run(prop, observable, circuit)
assert prop.noise is original_noise
print("Intercept error", abs(result.zero_noise_value - np.cos(0.4)))
print("Sweep", list(zip(result.noise_values, result.expectation_values)))
```

The fit function receives the sweep value first, followed by fit parameters.
Keyword arguments such as `p0` passed to `run` go to `curve_fit`.
The result contains the raw sweep, fitted parameters, and fit covariance.
The propagator configuration is restored after the sweep, including failures.

## Select a circuit noise model

Override `build_noise` to sweep a different model. This example uses the
Pauli depolarizing probability convention defined in the [noise guide](noise.md).
Only one parameter is swept. Other channel settings must remain fixed.

```python
from propaq.noise import DepolarizingNoise


class DepolarizingExtrapolator(ZeroNoiseExtrapolator):
    """
    Sweep the probability of the Pauli depolarizing channel.
    """

    def build_noise(self, value):
        """
        Return the channel definition for one probability.
        """
        return DepolarizingNoise(value)


physical_zne = DepolarizingExtrapolator(linear, noise_values=[0.01, 0.02, 0.03, 0.04])
physical_result = physical_zne.run(prop, observable, circuit)
np.testing.assert_allclose(physical_result.zero_noise_value, np.cos(0.4), atol=1e-9)
```

## Zero coefficient cutoff

`CoefficientCutoffExtrapolator` changes the coefficient cutoff already present
in the pipeline. Other settings remain fixed. A zero coefficient cutoff does
not remove weight truncation or other approximation sources.

```python
from propaq.extrapolators import CoefficientCutoffExtrapolator
from propaq.truncation import CoefficientTruncator, WeightTruncator

prop.set_truncation([WeightTruncator(1), CoefficientTruncator(0.0)])
prop.set_noise(None)
zce = CoefficientCutoffExtrapolator(linear, cutoff_values=[0.001, 0.002, 0.003, 0.004])
cutoff_result = zce.run(prop, observable, circuit)
assert prop.truncators[1].coefficient == 0.0
print("Zero coefficient cutoff estimate", cutoff_result.zero_cutoff_value)
```

A cutoff response can be discontinuous. A linear fit is not guaranteed to
model it. Therefore, it is recommended to explore different extrapolation ranges and compare with direct calculations at smaller cutoffs.

## Weight cutoffs and custom sweeps

`WeightCutoffExtrapolator` sweeps raw integer weight limits and evaluates its
fit at weight zero. 

Subclass `ZeroCutoffExtrapolator` to define a different sweep axis. Implement
`truncator_cls` to identify the pipeline entry and `build_truncator` to create
its replacement. For example, inverse weight gives zero a meaningful limit.

```python
from propaq.extrapolators import ZeroCutoffExtrapolator


class InverseWeightExtrapolator(ZeroCutoffExtrapolator):
    """
    Map inverse weight zero to unrestricted operator weight.
    """

    def truncator_cls(self):
        """
        Return the pipeline entry selected by the sweep.
        """
        return WeightTruncator

    def build_truncator(self, cutoff):
        """
        Return the integer weight limit for a nonnegative inverse weight.
        """
        if cutoff is None or cutoff == 0:
            return WeightTruncator(None)
        if cutoff < 0:
            raise ValueError("Inverse weight must be nonnegative")
        return WeightTruncator(int(round(1.0 / cutoff)))


inverse_sweep = InverseWeightExtrapolator(linear, cutoff_values=[1 / 2, 1 / 3, 1 / 4, 1 / 5])
assert inverse_sweep.build_truncator(0).weight is None
```

## Worked examples

- [Zero cutoff](../examples/usage/07_zero_cutoff_extrapolation.ipynb)
- [Zero noise](../examples/usage/08_zero_noise_extrapolation.ipynb)
