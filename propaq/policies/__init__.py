"""Python definitions for native noise and truncation policies."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from operator import index
from typing import TYPE_CHECKING, ClassVar, Literal

from propaq._policy_base import NoiseModel, Truncator
from propaq.bits import BitMask

if TYPE_CHECKING:
    from propaq._rust_core import CompiledNoisePolicy, CompiledTruncationPolicy
    from propaq.basis import Basis

__all__ = [
    "CompiledNoise",
    "CompiledTruncator",
    "PolicyBasisKind",
    "PolicyCompileError",
    "PolicyCounter",
    "PolicyTerm",
    "U64",
    "splitmix64",
    "u64",
]

_U64_MASK = (1 << 64) - 1


class PolicyCompileError(TypeError):
    """A policy definition uses an invalid parameter or unsupported source."""


class U64(int):
    """A scalar with unsigned 64-bit semantics in compiled policy code.

    Construct a value with `u64`. Compiled addition, subtraction, and
    multiplication wrap at 64 bits. Right shifts are logical. For Python
    reference calculations, use `u64` to wrap intermediate values.
    """

    __slots__ = ()

    def __new__(cls, value: int) -> U64:
        """Create an unsigned scalar after checking its range."""
        integer = index(value)
        if not 0 <= integer <= _U64_MASK:
            raise ValueError("unsigned values must fit in u64")
        return super().__new__(cls, integer)


def u64(value: int) -> U64:
    """Wrap an integer to the unsigned 64-bit range.

    Args:
        value: Integer to reduce modulo 2 to the power 64.
    """
    return U64(index(value) & _U64_MASK)


def splitmix64(value: int) -> U64:
    """Return one SplitMix64 hash of an integer.

    Args:
        value: Input word. Arithmetic wraps at 64 bits.
    """
    mixed = u64(value + 0x9E3779B97F4A7C15)
    mixed = u64((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9)
    mixed = u64((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB)
    return u64(mixed ^ (mixed >> 31))


class PolicyBasisKind(IntEnum):
    """Layout categories available to a compiled policy."""

    PAULI = 0
    MAJORANA = 1
    CUSTOM = 2


@dataclass(frozen=True, slots=True)
class PolicyTerm:
    """Read-only term and layer data for a policy method.

    `key` has the basis key width. `weight` uses the basis weight function.
    `n_units` counts basis units. `basis_kind` identifies the layout category.
    `layer_index` is zero-based and `n_layers` is the total layer count.
    The native policy receives these values directly.
    """

    key: BitMask
    weight: int
    n_units: int
    basis_kind: PolicyBasisKind
    layer_index: int = 0
    n_layers: int = 0

    @property
    def n_bits(self) -> int:
        """Return the logical key width in bits."""
        return self.key.n_bits

    @property
    def words(self) -> tuple[U64, ...]:
        """Return the logical key words with the least significant word first."""
        value = self.key.to_int()
        return tuple(u64(value >> (64 * index)) for index in range(self.word_count))

    @property
    def word_count(self) -> int:
        """Return the key stride in words, excluding storage padding."""
        return max(1, (self.key.n_bits + 63) // 64)

    @property
    def is_identity(self) -> bool:
        """Return true for an all-zero key."""
        return not self.key.any()


@dataclass(frozen=True, slots=True)
class PolicyCounter:
    """Declare a counter with an unsigned 64-bit initial value.

    Each compile operation creates a fresh counter. Runs share the counter
    when they use the same bound policy.
    """

    initial: int = 0

    def __post_init__(self) -> None:
        if type(self.initial) not in {int, U64} or not 0 <= self.initial <= _U64_MASK:
            raise ValueError("counter initial value must be an unsigned 64-bit integer")

    def next_u64(self) -> U64:
        """Return the previous value and increment the bound counter atomically.

        Use this operation in a compiled policy method. The counter wraps at
        64 bits. Batch rows execute in row order. Concurrent workers can
        interleave counter operations.
        """
        raise RuntimeError("counter operations require a compiled policy binding")


class CompiledNoise(NoiseModel):
    """Define a real coefficient factor with a method that compiles to native code.

    `evaluation_scope` defaults to `"auto"`, which can prepare a table for
    pure weight-only rules with a finite weight bound. Use `"term"` to
    evaluate for each term. Use `"weight_table"` to request table preparation
    for a weight-only rule, including counters.
    `required_basis` restricts a model whose physical meaning depends on one
    particular algebra. The default permits every basis.
    """

    evaluation_scope: Literal["auto", "term", "weight_table"] = "auto"
    required_basis: ClassVar[type[Basis] | None] = None

    @abstractmethod
    def factor(self, term: PolicyTerm) -> float:
        """Return the finite factor that multiplies a term's coefficient.

        Args:
            term: Term and layer view.
        """

    def compile(self, basis: type[Basis], n_units: int) -> CompiledNoisePolicy:
        """Compile and bind parameters and fresh counters for one basis geometry.

        Args:
            basis: Basis class used by the terms.
            n_units: Number of basis units.
        """
        from propaq.compiler.policy import compile_policy

        return compile_policy(self, basis, n_units)


class CompiledTruncator(Truncator):
    """Define a native predicate for retaining terms."""

    @abstractmethod
    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """Return true to retain the term at its original coefficient.

        Args:
            term: Term and layer view.
            magnitude: Absolute value of the coefficient.
        """

    def compile(self, basis: type[Basis], n_units: int) -> CompiledTruncationPolicy:
        """Compile and bind parameters and fresh counters for one basis geometry.

        Args:
            basis: Basis class used by the terms.
            n_units: Number of basis units.
        """
        from propaq.compiler.policy import compile_policy

        return compile_policy(self, basis, n_units)
