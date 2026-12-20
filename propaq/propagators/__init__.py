"""Core propagators for quantum simulation."""

from propaq._rust_core import PropagationResult as PropagationResult

from .abstract import AbstractPropagator as AbstractPropagator
from .abstract import CircuitLike as CircuitLike
from .abstract import SweepablePropagator as SweepablePropagator
from .generic import Propagator as Propagator
from .native import MajoranaPropagator as MajoranaPropagator
from .native import MajoranaSurrogatePropagator as MajoranaSurrogatePropagator
from .native import PauliPropagator as PauliPropagator
from .native import PauliSurrogatePropagator as PauliSurrogatePropagator
from .surrogate import SurrogatePropagator as SurrogatePropagator

AbstractPropagator.register(MajoranaPropagator)
AbstractPropagator.register(PauliPropagator)

__all__ = [
    "Propagator",
    "SurrogatePropagator",
    "MajoranaPropagator",
    "PauliPropagator",
    "AbstractPropagator",
    "CircuitLike",
    "SweepablePropagator",
    "PauliSurrogatePropagator",
    "MajoranaSurrogatePropagator",
    "PropagationResult",
]
