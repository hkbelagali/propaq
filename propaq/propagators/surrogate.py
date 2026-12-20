"""Build symbolic models from the instance-based algebra API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import isfinite
from os import PathLike
from typing import TYPE_CHECKING, Any

from propaq.basis import Basis, Expansion
from propaq.propagators._backend import (
    check_basis_type,
    check_initial_state,
    lower_circuit,
    require_n_units,
    words,
)
from propaq.propagators._policies import (
    logger_spec,
    noise_spec,
    public_truncators,
    truncation_spec,
)

if TYPE_CHECKING:
    from propaq._rust_core import CompiledNoisePolicy, Logger
    from propaq.circuits.circuit import Circuit
    from propaq.noise import BasisNoise, CompiledNoise, GateNoiseModel, UniformNoiseModel
    from propaq.noise.base import NoiseHooks
    from propaq.truncation import TruncationPolicy

    NoiseSpec = (
        BasisNoise
        | UniformNoiseModel
        | GateNoiseModel
        | CompiledNoise
        | CompiledNoisePolicy
        | NoiseHooks
    )
    TruncationSpec = object | list[object] | tuple[object, ...] | TruncationPolicy


@dataclass(frozen=True)
class _SurrogateConfig:
    """Validated settings of a `SurrogatePropagator`."""

    basis: type[Basis]
    truncation: Any = None
    logger: Any = None
    noise: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_basis_type(self.basis)


class SurrogatePropagator:
    """Compile symbolic action coefficients once for repeated evaluation.

    Args:
        basis: The `Basis` subclass to build surrogates in.
        truncation: An optional truncator, sequence of truncators, or policy.
        logger: An optional `Logger`.
        noise: An optional noise specification.
        **options: Further settings for the compiled propagator.

    Raises:
        TypeError: If `basis` is not a `Basis` subclass.
    """

    def __init__(
        self,
        *,
        basis: type[Basis],
        truncation: TruncationSpec | None = None,
        logger: Logger | None = None,
        noise: NoiseSpec | None = None,
        **options: Any,
    ) -> None:
        """Compile the symbolic specialization and configure build policies."""
        self._configure(
            _SurrogateConfig(
                basis=basis,
                truncation=truncation,
                logger=logger,
                noise=noise,
                options=dict(options),
            )
        )

    def _configure(self, config: _SurrogateConfig) -> None:
        """Build the backend for `config`, then adopt it.

        The propagator keeps its previous state when the build fails.
        """
        module = config.basis.compile(surrogate=True)
        options = dict(config.options)
        backend = module.SurrogatePropagator(
            noise=noise_spec(config.noise, module, config.basis),
            truncation=truncation_spec(config.truncation, module),
            logger=logger_spec(config.logger, module),
            **options,
        )
        self._config = config
        self.basis = config.basis
        self.noise = config.noise
        self.module = module
        self.backend = backend

    @property
    def truncators(self) -> list[Any]:
        """The public truncation specifications used by this builder."""
        return public_truncators(self._config.truncation)

    def set_truncation(self, truncation: TruncationSpec | None = None) -> None:
        """Replace build policies while retaining the basis and run settings."""
        self._configure(replace(self._config, truncation=truncation))

    def set_noise(self, noise: NoiseSpec | None = None) -> None:
        """Replace the noise specification used for symbolic builds."""
        self._configure(replace(self._config, noise=noise))

    def build(self, observable: Any, circuit: Circuit, *, initial_state: int = 0) -> Any:
        """Build a model whose evaluate and evaluate_batch methods accept angle slots.

        Raises:
            ValueError: If the observable does not match the basis, a coefficient
                is nonfinite, or `initial_state` does not fit in the system.
        """
        observable = Expansion(observable)
        if observable.basis is not self.basis:
            raise ValueError("observable must belong to the propagator's basis")
        n_units = require_n_units(observable)
        if any(not isfinite(c.real) or not isfinite(c.imag) for c in observable.terms.values()):
            raise ValueError("observable coefficients must be finite")
        check_initial_state(initial_state, n_units * self.basis.state_bits_per_unit())
        gates = lower_circuit(circuit, self.basis, self.module, n_units, symbolic=True)
        terms = [(words(term), coefficient) for term, coefficient in observable.items()]
        return self.backend.build(terms, n_units, gates, initial_state=initial_state)

    def load(self, path: str | PathLike[str]) -> Any:
        """Load a model for this propagator's symbolic representation."""
        return self.module.SurrogateModel.load(str(path))
