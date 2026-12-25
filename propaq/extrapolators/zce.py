"""
Zero-cutoff extrapolation with a curve fit.

The extrapolator sweeps the cutoff of one truncator in the pipeline of a propagator.
The cutoff can be a weight or a coefficient magnitude.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from propaq.datatypes.abstract import DiagState
from propaq.propagators import SweepablePropagator
from propaq.truncation import CoefficientTruncator, WeightTruncator


@dataclass
class ZCEResult:
    """
    The result of a zero-cutoff extrapolation, with the fit parameters and covariance.
    """

    zero_cutoff_value: float
    """
    The extrapolated expectation value at zero cutoff.
    """

    cutoff_values: list[float]
    """
    The cutoff values of the sweep.
    """
    expectation_values: list[float]
    """
    The expectation value at each cutoff value.
    """
    fit_params: np.ndarray
    """
    The fitted parameters.
    """
    fit_covariance: np.ndarray
    """
    The covariance matrix of the fitted parameters.
    """


class ZeroCutoffExtrapolator(ABC):
    """
    An abstract zero-cutoff extrapolator that uses a curve fit.

    A subclass selects the truncator to sweep. It must implement `truncator_cls` and
    `build_truncator`.
    """

    fitting_fn: Callable[..., float]
    """
    The function that `scipy.optimize.curve_fit` fits to the sweep.

    Its first argument is the cutoff value. The other arguments are the fit parameters.
    """

    cutoff_values: list[float]
    """
    The cutoff values to sweep.
    """

    def __init__(self, fitting_fn: Callable[..., float], cutoff_values: list[float]) -> None:
        """
        Construct an extrapolator with a fit function and cutoff values.

        Args:
            fitting_fn: The function to fit. Its first argument is the cutoff value.
            cutoff_values: The cutoff values to sweep.
        """
        self.fitting_fn = fitting_fn
        self.cutoff_values = list(cutoff_values)

    @abstractmethod
    def truncator_cls(self) -> type[object]:
        """
        Return the class of the truncator to sweep.

        The class identifies the truncator in the pipeline of the propagator.
        """
        ...

    @abstractmethod
    def build_truncator(self, cutoff: float | int | None) -> object:
        """
        Return a new truncator with the given cutoff.

        Args:
            cutoff: The cutoff value, or None for no cutoff.
        """
        ...

    def _set_cutoff(self, propagator: SweepablePropagator, cutoff: float | int | None) -> None:
        """
        Replace the matching truncator in the pipeline of the propagator.

        Raises:
            ValueError: If the pipeline has no truncator of the swept class.
        """
        truncators = list(propagator.truncators)
        idx = next(
            (i for i, t in enumerate(truncators) if isinstance(t, self.truncator_cls())), None
        )
        if idx is None:
            raise ValueError("Propagator has no truncation policy for this cutoff.")
        truncators[idx] = self.build_truncator(cutoff)
        propagator.set_truncation(truncators)

    def run(
        self,
        propagator: SweepablePropagator,
        observable: Any,
        circuit: Any,
        initial_state: DiagState = 0,
        **curve_fit_kwargs: Any,
    ) -> ZCEResult:
        """
        Sweep the cutoff values, fit the results, and extrapolate to zero cutoff.

        The method accepts any propagator that meets `SweepablePropagator`. It restores the
        original truncation pipeline at the end, also after an error.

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
            ValueError: If the pipeline has no truncator of the swept class.
            RuntimeError: If the curve fit does not converge.
        """
        # Truncators are immutable value objects, so the whole pipeline can be
        # snapshotted up front and restored wholesale afterwards
        original_truncators = list(propagator.truncators)

        try:
            expectation_values = []
            for cutoff in self.cutoff_values:
                self._set_cutoff(propagator, cutoff)
                result = propagator.expectation_value(
                    observable, circuit, initial_state=initial_state
                )
                expectation_values.append(result.expectation_value)
        finally:
            propagator.set_truncation(original_truncators)

        popt, pcov = curve_fit(
            self.fitting_fn, self.cutoff_values, expectation_values, **curve_fit_kwargs
        )
        zero_cutoff_value = float(self.fitting_fn(0.0, *popt))

        return ZCEResult(
            zero_cutoff_value=zero_cutoff_value,
            cutoff_values=self.cutoff_values,
            expectation_values=expectation_values,
            fit_params=popt,
            fit_covariance=pcov,
        )


class WeightCutoffExtrapolator(ZeroCutoffExtrapolator):
    """
    A zero-cutoff extrapolator that sweeps a weight cutoff.
    """

    def truncator_cls(self) -> type[object]:
        """
        Return the class of the truncator to sweep, which is `WeightTruncator`.
        """
        return WeightTruncator

    def build_truncator(self, cutoff: float | int | None) -> WeightTruncator:
        """
        Return a new `WeightTruncator` with the given cutoff.

        Args:
            cutoff: The weight cutoff, or None for no cutoff.
        """
        return WeightTruncator(int(cutoff) if cutoff is not None else None)


class CoefficientCutoffExtrapolator(ZeroCutoffExtrapolator):
    """
    A zero-cutoff extrapolator that sweeps a coefficient cutoff.
    """

    def truncator_cls(self) -> type[object]:
        """
        Return the class of the truncator to sweep, which is `CoefficientTruncator`.
        """
        return CoefficientTruncator

    def build_truncator(self, cutoff: float | int | None) -> CoefficientTruncator:
        """
        Return a new `CoefficientTruncator` with the given cutoff.

        Args:
            cutoff: The coefficient cutoff, or None for no cutoff.
        """
        return CoefficientTruncator(float(cutoff) if cutoff is not None else None)
