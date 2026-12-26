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
    Limit the grade of parameter-dependent scalar contributions.

    Constants have grade zero. Parameter-dependent factors such as sine and cosine have
    grade one. Multiplication adds grades. Contributions above `frequency` are removed.
    This grade is not a physical Fourier frequency. This truncator applies only to
    surrogate propagators. None disables the limit.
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
    Set the live-term threshold that activates lossy truncation.

    Below `min_terms`, lossy truncators are inactive. At or above the threshold, they can
    remove terms. The retained count can fall below the threshold. Merging and cancellation
    can also reduce the count. None disables this activation threshold.
    """

    _rust_base = _RustTermBudget


class Simplify(_RustSimplify, metaclass=_RustBackedMeta):
    """
    Simplify scalar expressions without loss in a surrogate build.

    The engine shares equivalent scalar subexpressions and applies value-preserving
    rewrites. This truncator applies only to surrogate propagators.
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
