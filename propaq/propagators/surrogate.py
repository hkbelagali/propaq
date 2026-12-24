"""
Build surrogate models for any compiled basis.
"""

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
    """
    The validated settings of a `SurrogatePropagator`.
    """

    basis: type[Basis]
    truncation: Any = None
    logger: Any = None
    noise: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_basis_type(self.basis)


class SurrogatePropagator:
    """
    A builder of surrogate models for any `Basis` subclass.

    One build propagates the observable with symbolic angles. The resulting model then
    evaluates many sets of angles.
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
        """
        Compile the symbolic basis and configure the engine.

        Args:
            basis: The `Basis` subclass for the propagation.
            truncation: An optional truncator, sequence of truncators, or policy.
            logger: An optional `Logger`.
            noise: An optional noise specification.
            **options: More settings for the compiled propagator.

        Raises:
            TypeError: If `basis` is not a `Basis` subclass.
        """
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
        """
        Build the engine for `config`, then store both.

        The propagator keeps its previous state if the build fails.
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
        """
        The current truncation pipeline, in application order.
        """
        return public_truncators(self._config.truncation)

    def set_truncation(self, truncation: TruncationSpec | None = None) -> None:
        """
        Replace the truncation pipeline and keep the other settings.

        Args:
            truncation: The new truncator, sequence of truncators, or policy. None
                disables truncation.
        """
        self._configure(replace(self._config, truncation=truncation))

    def set_noise(self, noise: NoiseSpec | None = None) -> None:
        """
        Replace the noise and keep the other settings.

        Args:
            noise: The new noise specification, or None to disable noise.
        """
        self._configure(replace(self._config, noise=noise))

    def build(self, observable: Any, circuit: Circuit, *, initial_state: int = 0) -> Any:
        """
        Build a surrogate model for an observable and a circuit.

        The `evaluate` and `evaluate_batch` methods of the model accept one value for each
        angle slot.

        Args:
            observable: A basis term or an `Expansion` in the basis of this propagator.
            circuit: The circuit, with a `Parameter` for each symbolic angle.
            initial_state: The computational reference state, as an integer bitmask.

        Returns:
            The compiled surrogate model.

        Raises:
            ValueError: If the observable does not match the basis, if a coefficient is
                not finite, or if `initial_state` does not fit in the system.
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
        """
        Load a surrogate model from a file.

        Args:
            path: The path of a file that the model `save` method wrote.

        Returns:
            The loaded surrogate model.
        """
        return self.module.SurrogateModel.load(str(path))
