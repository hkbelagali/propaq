"""
Truncators for numerical and surrogate propagators.
"""

from propaq._rust_core import CoefficientTruncator as _RustCoefficientTruncator
from propaq._rust_core import CompiledTruncationPolicy as _RustCompiledTruncationPolicy
from propaq._rust_core import FrequencyTruncationPolicy as FrequencyTruncationPolicy
from propaq._rust_core import FrequencyTruncator as _RustFrequencyTruncator
from propaq._rust_core import Simplify as _RustSimplify
from propaq._rust_core import TermBudget as _RustTermBudget
from propaq._rust_core import TruncationPolicy as TruncationPolicy
from propaq._rust_core import WeightTruncator as _RustWeightTruncator
from propaq.policies import CompiledTruncator as CompiledTruncator

from ._apply import ResolvedTruncation as ResolvedTruncation
from ._apply import resolve_truncation as resolve_truncation
from .base import Truncator as Truncator


class _RustBackedMeta(type):
    """
    A metaclass that makes `isinstance` accept the bare Rust instance.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        # Every class that uses this metaclass defines `_rust_base`. A metaclass cannot declare it.
        return type.__instancecheck__(cls, instance) or isinstance(instance, cls._rust_base)  # type: ignore[attr-defined]


class FrequencyTruncator(_RustFrequencyTruncator, metaclass=_RustBackedMeta):
    """
    Remove monomials with too many trigonometric factors.

    The frequency of a monomial is its number of sine and cosine factors. This truncator
    applies only to surrogate propagators.
    """

    _rust_base = _RustFrequencyTruncator


class CoefficientTruncator(_RustCoefficientTruncator, metaclass=_RustBackedMeta):
    """
    Remove contributions whose coefficient magnitude is below `coefficient`.
    """

    _rust_base = _RustCoefficientTruncator


class WeightTruncator(_RustWeightTruncator, metaclass=_RustBackedMeta):
    """
    Remove terms whose basis-defined weight is larger than `weight`.

    This truncator applies to numerical and surrogate propagators. It has no universal
    error bound. Its effect depends on the observable, circuit, and initial state.
    """

    _rust_base = _RustWeightTruncator


class TermBudget(_RustTermBudget, metaclass=_RustBackedMeta):
    """
    Set a minimum number of live terms for truncation.

    While the number of live terms is below `min_terms`, the other lossy truncators have
    no effect. Thus, propagation stays exact until the operator grows. None disables the
    minimum.
    """

    _rust_base = _RustTermBudget


class Simplify(_RustSimplify, metaclass=_RustBackedMeta):
    """
    Combine equal monomials without loss in a surrogate build.

    The engine combines monomials with the same trigonometric factors and adds their
    scalars. This truncator applies only to surrogate propagators.
    """

    _rust_base = _RustSimplify


# Register the Rust base classes so both the Python wrappers above
# and the bare Rust instances returned by a propagator's
# ``truncators`` getter satisfy ``isinstance(_, Truncator)``.
for _base in (
    _RustFrequencyTruncator,
    _RustCoefficientTruncator,
    _RustWeightTruncator,
    _RustTermBudget,
    _RustSimplify,
    _RustCompiledTruncationPolicy,
):
    Truncator.register(_base)

__all__ = [
    "Truncator",
    "FrequencyTruncator",
    "CoefficientTruncator",
    "WeightTruncator",
    "TermBudget",
    "Simplify",
    "CompiledTruncator",
    "TruncationPolicy",
    "FrequencyTruncationPolicy",
    "resolve_truncation",
    "ResolvedTruncation",
]
