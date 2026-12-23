"""
Python definitions for native noise and truncation policies.
"""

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
    """
    Report an invalid parameter or unsupported source in a policy definition.
    """


class U64(int):
    """
    A scalar with unsigned 64-bit semantics in compiled policy code.

    Construct a value with `u64`. Compiled addition, subtraction, and
    multiplication wrap at 64 bits. Right shifts are logical. For Python
    reference calculations, use `u64` to wrap intermediate values.
    """

    __slots__ = ()

    def __new__(cls, value: int) -> U64:
        """
        Create an unsigned scalar after a range check.

        Args:
            value: An integer that fits in 64 unsigned bits.

        Raises:
            ValueError: If `value` is outside the unsigned 64-bit range.
        """
        integer = index(value)
        if not 0 <= integer <= _U64_MASK:
            raise ValueError("unsigned values must fit in u64")
        return super().__new__(cls, integer)


def u64(value: int) -> U64:
    """
    Wrap an integer to the unsigned 64-bit range.

    Args:
        value: The integer to reduce modulo 2 to the power 64.

    Returns:
        The wrapped scalar.
    """
    return U64(index(value) & _U64_MASK)


def splitmix64(value: int) -> U64:
    """
    Return one SplitMix64 hash of an integer.

    Args:
        value: The input word. Arithmetic wraps at 64 bits.
    """
    mixed = u64(value + 0x9E3779B97F4A7C15)
    mixed = u64((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9)
    mixed = u64((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB)
    return u64(mixed ^ (mixed >> 31))


class PolicyBasisKind(IntEnum):
    """
    Layout categories available to a compiled policy.
    """

    PAULI = 0
    """
    The Pauli key layout.
    """
    MAJORANA = 1
    """
    The Majorana key layout.
    """
    CUSTOM = 2
    """
    The key layout of any other basis.
    """


@dataclass(frozen=True, slots=True)
class PolicyTerm:
    """
    Read-only term and layer data for a policy method.

    The native policy receives these values directly.
    """

    key: BitMask
    """
    The complete term key.
    """
    weight: int
    """
    The weight that the basis assigns to the term.
    """
    n_units: int
    """
    The number of basis units.
    """
    basis_kind: PolicyBasisKind
    """
    The layout category of the key.
    """
    layer_index: int = 0
    """
    The index of the layer, starting from zero.
    """
    n_layers: int = 0
    """
    The total number of layers.
    """

    @property
    def n_bits(self) -> int:
        """
        The logical key width in bits.
        """
        return self.key.n_bits

    @property
    def words(self) -> tuple[U64, ...]:
        """
        The logical key words, with the least significant word first.
        """
        value = self.key.to_int()
        return tuple(u64(value >> (64 * index)) for index in range(self.word_count))

    @property
    def word_count(self) -> int:
        """
        The number of key words, without storage padding.
        """
        return max(1, (self.key.n_bits + 63) // 64)

    @property
    def is_identity(self) -> bool:
        """
        Whether all key bits are zero.
        """
        return not self.key.any()


@dataclass(frozen=True, slots=True)
class PolicyCounter:
    """
    Declare a counter with an unsigned 64-bit initial value.

    Each compile operation creates a fresh counter. Runs share the counter
    when they use the same bound policy.
    """

    initial: int = 0
    """
    The initial value.
    """

    def __post_init__(self) -> None:
        if type(self.initial) not in {int, U64} or not 0 <= self.initial <= _U64_MASK:
            raise ValueError("counter initial value must be an unsigned 64-bit integer")

    def next_u64(self) -> U64:
        """
        Return the previous value and increment the bound counter atomically.

        Use this operation in a compiled policy method. The counter wraps at
        64 bits. Batch rows execute in row order. Concurrent workers can
        interleave counter operations.

        Raises:
            RuntimeError: If Python calls the method outside a compiled policy.
        """
        raise RuntimeError("counter operations require a compiled policy binding")


class CompiledNoise(NoiseModel):
    """
    Define a real coefficient factor with a method that compiles to native code.

    Subclass this class and implement `factor`.
    """

    evaluation_scope: Literal["auto", "term", "weight_table"] = "auto"
    """
    When the engine evaluates the factor.

    The `"auto"` scope can prepare a table for a pure rule that depends only on a
    bounded weight. The `"term"` scope evaluates the factor for each term. The
    `"weight_table"` scope requests a table for a weight-only rule, including a
    rule with counters.
    """
    required_basis: ClassVar[type[Basis] | None] = None
    """
    The only basis that the model accepts, or None for every basis.
    """

    @abstractmethod
    def factor(self, term: PolicyTerm) -> float:
        """
        Return the finite factor that multiplies the coefficient of a term.

        Args:
            term: The term and layer data.
        """

    def compile(self, basis: type[Basis], n_units: int) -> CompiledNoisePolicy:
        """
        Compile the model and bind it to one basis and system size.

        The method binds the current parameters and creates fresh counters.

        Args:
            basis: The basis class of the terms.
            n_units: The number of basis units.

        Returns:
            The bound policy.

        Raises:
            PolicyCompileError: If the compiler does not support the definition.
        """
        from propaq.compiler.policy import compile_policy

        return compile_policy(self, basis, n_units)


class CompiledTruncator(Truncator):
    """
    Define a predicate that selects the terms to retain.

    Subclass this class and implement `keep`. The method compiles to native code.
    """

    @abstractmethod
    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """
        Return True to retain the term with its original coefficient.

        Args:
            term: The term and layer data.
            magnitude: The absolute value of the coefficient.
        """

    def compile(self, basis: type[Basis], n_units: int) -> CompiledTruncationPolicy:
        """
        Compile the predicate and bind it to one basis and system size.

        The method binds the current parameters and creates fresh counters.

        Args:
            basis: The basis class of the terms.
            n_units: The number of basis units.

        Returns:
            The bound policy.

        Raises:
            PolicyCompileError: If the compiler does not support the definition.
        """
        from propaq.compiler.policy import compile_policy

        return compile_policy(self, basis, n_units)
