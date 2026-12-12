"""Convert public policy specifications to a compiled module's classes."""

from __future__ import annotations

from typing import Any, Final

from propaq.basis import Basis
from propaq.noise import BasisNoise
from propaq.truncation import (
    CoefficientTruncator,
    FrequencyTruncator,
    TermBudget,
    WeightTruncator,
)

#: The constructor argument of each single-cutoff truncator, by class name.
_CUTOFF_FIELDS: Final = {
    "WeightTruncator": "weight",
    "CoefficientTruncator": "coefficient",
    "FrequencyTruncator": "frequency",
    "TermBudget": "min_terms",
}

#: The truncator class that a cutoff key of a policy dictionary builds.
_CUTOFF_CLASSES: Final[dict[str, type]] = {
    "weight": WeightTruncator,
    "coefficient": CoefficientTruncator,
    "frequency": FrequencyTruncator,
    "min_terms": TermBudget,
}


def noise_spec(value: Any, module: Any, basis: type[Basis]) -> Any:
    """Lower damping, plugins, or a compiled basis channel.

    Native plugins already use the shared runtime classes. Keep their context
    instead of loading the library and constructing another plugin instance.

    Args:
        value: The public noise specification.
        module: The compiled module that receives the specification.
        basis: The basis class of the propagator.

    Raises:
        ValueError: If `value` is a `BasisNoise` and `basis` has no `noise` method.
    """
    if isinstance(value, BasisNoise):
        if not hasattr(basis, "noise"):
            raise ValueError("this basis has no compiled noise method")
        return {"action": value.strength}
    name = type(value).__name__
    if name == "UniformNoiseModel":
        return module.UniformNoiseModel(value.damping)
    return value


def truncation_spec(value: Any, module: Any) -> Any:
    """Lower shared numerical and symbolic truncator specifications.

    Native plugin instances retain their existing context.
    """
    if isinstance(value, list | tuple):
        return [truncation_spec(item, module) for item in value]
    name = type(value).__name__
    if name in _CUTOFF_FIELDS:
        return getattr(module, name)(getattr(value, _CUTOFF_FIELDS[name]))
    if name == "Simplify":
        return module.Simplify()
    if name == "TruncationPolicy":
        return {
            "weight": value.weight_cutoff,
            "coefficient": value.coeff_cutoff,
            "min_terms": value.min_terms,
        }
    if name == "FrequencyTruncationPolicy":
        return {
            "frequency": value.max_frequency,
            "weight": value.weight_cutoff,
            "min_terms": value.min_terms,
        }
    return value


def logger_spec(value: Any, module: Any) -> Any:
    """Create a module-local logger from its public configuration."""
    return None if value is None else module.Logger(value.filename, value.log_every)


def public_truncators(value: Any) -> list[Any]:
    """Normalize a public policy into its constituent truncators."""
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return list(value)
    name = type(value).__name__
    if name in {"TruncationPolicy", "FrequencyTruncationPolicy"}:
        fields = {"weight": value.weight_cutoff, "min_terms": value.min_terms}
        if name == "FrequencyTruncationPolicy":
            fields["frequency"] = value.max_frequency
        else:
            fields["coefficient"] = value.coeff_cutoff
        value = fields
    if isinstance(value, dict):
        return [
            cls(value[key]) for key, cls in _CUTOFF_CLASSES.items() if value.get(key) is not None
        ]
    return [value]
