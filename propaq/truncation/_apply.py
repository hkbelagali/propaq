"""
Interpret a truncation pipeline for a propagator that Python defines.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias, cast

from propaq._rust_core import CoefficientTruncator as _RustCoefficientTruncator
from propaq._rust_core import CompiledTruncationPolicy as _RustCompiledTruncationPolicy
from propaq._rust_core import FrequencyTruncator as _RustFrequencyTruncator
from propaq._rust_core import Simplify as _RustSimplify
from propaq._rust_core import TermBudget as _RustTermBudget
from propaq._rust_core import TruncationPolicy
from propaq._rust_core import WeightTruncator as _RustWeightTruncator
from propaq.policies import CompiledTruncator

if TYPE_CHECKING:
    from collections.abc import Sequence

_SURROGATE_ONLY = (_RustFrequencyTruncator, _RustSimplify)

_NUMERICAL_ONLY = (_RustCompiledTruncationPolicy, CompiledTruncator)

_SUPPORTED = (_RustWeightTruncator, _RustCoefficientTruncator, _RustTermBudget)

_Truncator: TypeAlias = "_RustWeightTruncator | _RustCoefficientTruncator | _RustTermBudget"


def resolve_truncation(
    truncation: object | Sequence[object] | TruncationPolicy | None = None,
) -> list[_Truncator]:
    """
    Convert a `truncation` argument into a list of truncators.

    Args:
        truncation: A truncator, a sequence of truncators, a `TruncationPolicy`, or
            None.

    Returns:
        The truncators, in application order.

    Raises:
        TypeError: If an element has an unsupported form. `FrequencyTruncator` and
            `Simplify` need a surrogate propagator. `CompiledTruncator` needs the
            Rust engine.
    """
    if truncation is None:
        ops: list[object] = []
    elif isinstance(truncation, TruncationPolicy):
        ops = []
        if truncation.weight_cutoff is not None:
            ops.append(_RustWeightTruncator(weight=truncation.weight_cutoff))
        if truncation.coeff_cutoff > 0.0:
            ops.append(_RustCoefficientTruncator(coefficient=truncation.coeff_cutoff))
        if truncation.min_terms is not None:
            ops.append(_RustTermBudget(min_terms=truncation.min_terms))
    elif isinstance(truncation, list | tuple):
        ops = list(truncation)
    else:
        ops = [truncation]

    for op in ops:
        if isinstance(op, _SURROGATE_ONLY):
            raise TypeError(
                f"{type(op).__name__} only applies to surrogate propagation. Use "
                "WeightTruncator / CoefficientTruncator / TermBudget with a "
                "numerical propagator"
            )
        if isinstance(op, _NUMERICAL_ONLY):
            raise TypeError(
                "CompiledTruncator is applied by the Rust engine, which a "
                "pure-Python propagator (AbstractPropagator) does not run. Use "
                "WeightTruncator / CoefficientTruncator / TermBudget instead"
            )
        if not isinstance(op, _SUPPORTED):
            raise TypeError(
                "truncation must be a truncator (WeightTruncator/CoefficientTruncator/"
                "TermBudget/FrequencyTruncator/Simplify/CompiledTruncator), a sequence of "
                f"truncators, a TruncationPolicy, or None, got {type(op).__name__}"
            )

    return cast("list[_Truncator]", ops)


@dataclass(frozen=True, slots=True)
class ResolvedTruncation:
    """
    The cutoff values of a truncation pipeline.
    """

    weight_cutoff: int | None = None
    """
    The largest retained weight, or None for no cutoff.
    """
    coeff_cutoff: float | None = None
    """
    The smallest retained coefficient magnitude, or None for no cutoff.
    """
    min_terms: int | None = None
    """
    The number of live terms below which no cutoff applies, or None.
    """

    @classmethod
    def from_truncators(cls, truncators: Sequence[_Truncator]) -> ResolvedTruncation:
        """
        Combine a list of truncators into one set of cutoff values.

        If two truncators have the same type, the last one applies.

        Args:
            truncators: The truncators from `resolve_truncation`.

        Returns:
            The combined cutoff values.
        """
        weight_cutoff = coeff_cutoff = min_terms = None
        for op in truncators:
            if isinstance(op, _RustWeightTruncator):
                weight_cutoff = op.weight
            elif isinstance(op, _RustCoefficientTruncator):
                coeff_cutoff = op.coefficient
            elif isinstance(op, _RustTermBudget):
                min_terms = op.min_terms
        return cls(weight_cutoff=weight_cutoff, coeff_cutoff=coeff_cutoff, min_terms=min_terms)

    def at_size(self, n_live: int) -> ResolvedTruncation:
        """
        Return the cutoff values for a term sum of a given size.

        Below `min_terms`, the result has no weight or coefficient cutoff. Otherwise, the
        result is this object.

        Args:
            n_live: The number of live terms before the next gate.
        """
        if self.min_terms is not None and n_live < self.min_terms:
            return replace(self, weight_cutoff=None, coeff_cutoff=None)
        return self

    def admits(self, weight: int, coeff: complex) -> bool:
        """
        Return whether the cutoffs retain a term.

        Args:
            weight: The weight of the term.
            coeff: The coefficient of the term.
        """
        if self.weight_cutoff is not None and weight > self.weight_cutoff:
            return False
        return not (self.coeff_cutoff is not None and abs(coeff) < self.coeff_cutoff)
