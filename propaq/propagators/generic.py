"""Run compiled basis actions through the shared backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import TYPE_CHECKING, Any, Literal

from propaq._rust_core import PropagationResult
from propaq.basis import Basis, Expansion
from propaq.noise import BasisNoise
from propaq.propagators._backend import (
    check_basis_type,
    check_initial_state,
    from_backend,
    lower_circuit,
    require_n_units,
    storage_dtype,
    to_backend,
)
from propaq.propagators._policies import (
    logger_spec,
    noise_spec,
    public_truncators,
    truncation_spec,
)

if TYPE_CHECKING:
    from propaq._rust_core import CompiledNoisePolicy
    from propaq.circuits.circuit import Circuit
    from propaq.noise import CompiledNoise, GateNoiseModel, UniformNoiseModel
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
class _PropagatorConfig:
    """Validated settings of a `Propagator`.

    The checks that involve more than one field run when the object is created.
    A changed copy comes from `dataclasses.replace`, so every copy is validated.
    """

    basis: type[Basis]
    noise: Any = None
    truncation: Any = None
    dtype: Literal["float64", "float32", "complex128"] | None = None
    clifford_frame: bool = False
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_basis_type(self.basis)
        if self.dtype not in (None, "float64", "float32", "complex128"):
            raise ValueError("dtype must be float64, float32, complex128, or None")
        if not isinstance(self.clifford_frame, bool):
            raise TypeError("clifford_frame must be a boolean")
        if isinstance(self.noise, BasisNoise) and not hasattr(self.basis, "noise"):
            raise ValueError("this basis has no compiled noise method")
        if self.clifford_frame and not self.basis.clifford_frame:
            raise ValueError("this basis does not declare the clifford_frame capability")


class Propagator:
    """A basis-independent frontend to the compiled propagation engine.

    Args:
        basis: The `Basis` subclass to propagate in.
        noise: An optional noise specification.
        truncation: An optional truncator, sequence of truncators, or policy.
        dtype: The coefficient storage dtype. None selects the basis default.
        clifford_frame: Whether to request the Clifford frame. The frame applies
            only when no noise and no truncation are set.
        **options: Further settings for the compiled propagator, such as `logger`.

    Raises:
        TypeError: If `basis` is not a `Basis` subclass or `clifford_frame` is not a bool.
        ValueError: If `dtype` is not supported, or if the basis lacks a capability
            that `noise` or `clifford_frame` needs.
    """

    def __init__(
        self,
        *,
        basis: type[Basis],
        noise: NoiseSpec | None = None,
        truncation: TruncationSpec | None = None,
        dtype: Literal["float64", "float32", "complex128"] | None = None,
        clifford_frame: bool = False,
        **options: Any,
    ) -> None:
        """Compile a basis and configure its shared backend."""
        self._configure(
            _PropagatorConfig(
                basis=basis,
                noise=noise,
                truncation=truncation,
                dtype=dtype,
                clifford_frame=clifford_frame,
                options=dict(options),
            )
        )

    def _configure(self, config: _PropagatorConfig) -> None:
        """Build the backend for `config`, then adopt it.

        The propagator keeps its previous state when the build fails.
        """
        clifford_frame = (
            config.clifford_frame and config.noise is None and config.truncation is None
        )
        module = config.basis.compile(clifford_frame=clifford_frame)
        options = dict(config.options)
        if options.get("logger") is not None:
            options["logger"] = logger_spec(options["logger"], module)
        backend = module.Propagator(
            noise=noise_spec(config.noise, module, config.basis),
            truncation=truncation_spec(config.truncation, module),
            **options,
        )
        truncation = config.truncation
        self._config = replace(
            config,
            truncation=tuple(truncation) if isinstance(truncation, list | tuple) else truncation,
        )
        self.basis = config.basis
        self.dtype = config.dtype
        self.clifford_frame = clifford_frame
        self.module = module
        self.backend = backend

    @property
    def noise(self) -> Any:
        """The configured public noise specification."""
        return self._config.noise

    def set_noise(self, noise: NoiseSpec | None) -> None:
        """Replace the noise policy, retaining the other run settings."""
        self._configure(replace(self._config, noise=noise))

    def set_truncation(self, truncation: TruncationSpec | None) -> None:
        """Replace the truncation pipeline, retaining the other run settings."""
        self._configure(replace(self._config, truncation=truncation))

    @property
    def truncators(self) -> list[Any]:
        """Public truncator specifications used by cutoff extrapolators."""
        return public_truncators(self._config.truncation)

    def _inputs(
        self, observable: Any, circuit: Circuit, *, dtype: str | None = None
    ) -> tuple[Expansion, Any, Any]:
        observable = Expansion(observable)
        if observable.basis is not self.basis:
            raise ValueError("observable must belong to the propagator's basis")
        gates = lower_circuit(circuit, self.basis, self.module, require_n_units(observable))
        dtype = storage_dtype(observable, self.dtype or dtype)
        return (
            observable,
            to_backend(observable, self.module, dtype=dtype),
            gates,
        )

    def propagate(
        self,
        observable: Any,
        circuit: Circuit,
        *,
        filename: str | PathLike[str] | None = None,
    ) -> Expansion:
        """Back-propagate the observable and return a public expansion.

        Raises:
            ValueError: If the observable or circuit does not match the basis or size.
        """
        observable, terms, gates = self._inputs(observable, circuit)
        result = self.backend.propagate(terms, gates, filename=filename)
        return from_backend(result, self.basis, require_n_units(observable))

    def expectation_value(
        self,
        observable: Any,
        circuit: Circuit,
        *,
        initial_state: int = 0,
        filename: str | PathLike[str] | None = None,
    ) -> PropagationResult:
        """Return a real expectation and backend propagation diagnostics.

        Raises:
            ValueError: If the inputs do not match the basis or size, or if
                `initial_state` does not fit in the system.
        """
        observable, terms, gates = self._inputs(observable, circuit)
        n_units = require_n_units(observable)
        check_initial_state(initial_state, n_units * self.basis.state_bits_per_unit())
        result: PropagationResult = self.backend.expectation_value(
            terms, gates, initial_state=initial_state, filename=filename
        )
        return result
