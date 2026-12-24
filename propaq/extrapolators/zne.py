"""
Zero-noise extrapolation with a curve fit.

The extrapolator sweeps the strength of a single-parameter noise model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import curve_fit

from propaq.datatypes.abstract import DiagState
from propaq.noise import UniformNoiseModel
from propaq.propagators.abstract import SweepablePropagator

if TYPE_CHECKING:
    from propaq.noise import BasisNoise, CompiledNoise, GateNoiseModel
    from propaq.noise.base import NoiseHooks


@dataclass
class ZNEResult:
    """
    The result of a zero-noise extrapolation, with the fit parameters and covariance.
    """

    zero_noise_value: float
    """
    The extrapolated expectation value at zero noise.
    """

    noise_values: list[float]
    """
    The noise values of the sweep.
    """
    expectation_values: list[float]
    """
    The expectation value at each noise value.
    """
    fit_params: np.ndarray
    """
    The fitted parameters.
    """
    fit_covariance: np.ndarray
    """
    The covariance matrix of the fitted parameters.
    """


class ZeroNoiseExtrapolator:
    """
    A zero-noise extrapolator that uses a curve fit.

    The default sweep changes the damping rate of a `UniformNoiseModel`. Override
    `build_noise` in a subclass to sweep another noise model.
    """

    fitting_fn: Callable[..., float]
    """
    The function that `scipy.optimize.curve_fit` fits to the sweep.

    Its first argument is the noise value. The other arguments are the fit parameters.
    """

    noise_values: list[float]
    """
    The noise values to sweep.
    """

    def __init__(self, fitting_fn: Callable[..., float], noise_values: list[float]) -> None:
        """
        Construct an extrapolator with a fit function and noise values.

        Args:
            fitting_fn: The function to fit. Its first argument is the noise value.
            noise_values: The noise values to sweep.
        """
        self.fitting_fn = fitting_fn
        self.noise_values = list(noise_values)

    def build_noise(
        self, value: float
    ) -> UniformNoiseModel | GateNoiseModel | CompiledNoise | BasisNoise | NoiseHooks:
        """
        Return a new noise model for one sweep value.

        The default is `UniformNoiseModel(value)`. Override this method to sweep one parameter
        of another noise model.

        Args:
            value: The noise value of the sweep.
        """
        return UniformNoiseModel(value)

    def run(
        self,
        propagator: SweepablePropagator,
        observable: Any,
        circuit: Any,
        initial_state: DiagState = 0,
        **curve_fit_kwargs: Any,
    ) -> ZNEResult:
        """
        Sweep the noise values, fit the results, and extrapolate to zero noise.

        The method accepts any propagator that meets `SweepablePropagator`. It restores the
        original noise model at the end, also after an error.

        Args:
            propagator: The propagator for the sweep.
            observable: The observable to measure.
            circuit: The circuit to propagate through.
            initial_state: The computational reference state.
            **curve_fit_kwargs: Keyword arguments for `scipy.optimize.curve_fit`, such
                as `p0`.

        Returns:
            The extrapolated value and the fit details.

        Raises:
            RuntimeError: If the curve fit does not converge.
        """
        original_noise = propagator.noise
        try:
            expectation_values = []
            for val in self.noise_values:
                propagator.set_noise(self.build_noise(val))
                result = propagator.expectation_value(
                    observable, circuit, initial_state=initial_state
                )
                expectation_values.append(result.expectation_value)
        finally:
            propagator.set_noise(original_noise)

        popt, pcov = curve_fit(
            self.fitting_fn, self.noise_values, expectation_values, **curve_fit_kwargs
        )
        zero_noise_value = float(self.fitting_fn(0.0, *popt))

        return ZNEResult(
            zero_noise_value=zero_noise_value,
            noise_values=self.noise_values,
            expectation_values=expectation_values,
            fit_params=popt,
            fit_covariance=pcov,
        )
