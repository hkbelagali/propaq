"""Convert public policy specifications to a compiled module's classes."""


def noise_spec(value, module, basis):
    """Lower damping, plugins, or a compiled basis channel."""
    from propaq.noise import BasisNoise

    if isinstance(value, BasisNoise):
        if not hasattr(basis, "noise"):
            raise ValueError("this basis has no compiled noise method")
        return {"action": value.strength}
    name = type(value).__name__
    if name == "UniformNoiseModel":
        return module.UniformNoiseModel(value.damping)
    if name == "NativeNoiseModel" and hasattr(value, "_plugin_spec"):
        return module.NativeNoiseModel(*value._plugin_spec)
    return value


def truncation_spec(value, module):
    """Lower shared numerical and symbolic truncator specifications."""
    if isinstance(value, list | tuple):
        return [truncation_spec(item, module) for item in value]
    name = type(value).__name__
    if name == "NativeTruncator" and hasattr(value, "_plugin_spec"):
        return module.NativeTruncator(*value._plugin_spec)
    fields = {
        "WeightTruncator": "weight",
        "CoefficientTruncator": "coefficient",
        "FrequencyTruncator": "frequency",
        "TermBudget": "min_terms",
    }
    if name in fields:
        return getattr(module, name)(getattr(value, fields[name]))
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


def logger_spec(value, module):
    """Create a module-local logger from its public configuration."""
    return None if value is None else module.Logger(value.filename, value.log_every)


def public_truncators(value):
    """Normalize a public policy into its constituent truncators."""
    from propaq.truncation import (
        CoefficientTruncator,
        FrequencyTruncator,
        TermBudget,
        WeightTruncator,
    )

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
        classes = {
            "weight": WeightTruncator,
            "coefficient": CoefficientTruncator,
            "frequency": FrequencyTruncator,
            "min_terms": TermBudget,
        }
        return [cls(value[key]) for key, cls in classes.items() if value.get(key) is not None]
    return [value]
