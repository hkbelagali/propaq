"""
Abstract base classes for operator terms and term sums.
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, NewType, TypeAlias, TypeVar

if TYPE_CHECKING:
    from propaq._rust_core import TruncationPolicy

BitMask = NewType("BitMask", int)

_T = TypeVar("_T", bound="AbstractTerm")

# A computational basis state
DiagState: TypeAlias = "int | Sequence[int]"


@dataclass(frozen=True, slots=True)
class AbstractTerm(ABC):
    """
    An abstract monomial of an operator basis.

    `PauliString` and `MajoranaMonomial` are examples. A subclass must implement the
    abstract members. Two hooks have defaults. The default `dagger` assumes a Hermitian
    term. The default `from_bytes` raises `NotImplementedError`, because only term file
    input needs it.
    """

    @property
    @abstractmethod
    def weight(self) -> int:
        """
        The number of non-identity single-site operators in the term.
        """

    @property
    @abstractmethod
    def n_units(self) -> int:
        """
        The number of units on which the term is defined, such as qubits or modes.
        """

    @abstractmethod
    def commutes_with(self: _T, other: _T) -> bool:
        """
        Return whether this term commutes with another term.

        Args:
            other: The other term.
        """

    @abstractmethod
    def to_bytes(self) -> bytes:
        """
        Return the term as bytes.
        """

    @abstractmethod
    def __matmul__(self: _T, other: _T) -> tuple[complex, _T]:
        """
        Multiply two terms and return `(phase, product_term)`.
        """

    @abstractmethod
    def __hash__(self) -> int:
        """
        Return a hash that is equal for terms that are equal up to a phase.
        """

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """
        Return whether two terms are equal up to a phase.
        """

    @abstractmethod
    def trace_with_diag_state(self, diag_state: DiagState) -> complex:
        r"""
        Return the diagonal expectation \(\langle f | T | f \rangle\) in a basis state.

        Args:
            diag_state: The reference state. `PauliString` and `MajoranaMonomial` accept
                an integer bitmask.
        """

    def dagger(self: _T) -> tuple[complex, _T]:
        """
        Return the Hermitian conjugate as a phase and a term.

        The default assumes a Hermitian term and returns `(1, self)`. Override this method
        if the basis elements are not self-adjoint, such as qudit Weyl strings.
        """
        return (1 + 0j, self)

    @property
    def words(self) -> list[int]:
        """
        The term key as little-endian 64-bit words.

        A noise model that defines `damping_factor_term` reads this value. The default packs
        the output of `to_bytes` and pads the last word with zeros. Override this property if
        the basis has a different word layout.
        """
        data = self.to_bytes()
        if not data:
            return [0]
        padded = data + b"\x00" * (-len(data) % 8)
        return list(struct.unpack(f"<{len(padded) // 8}Q", padded))

    @classmethod
    def from_bytes(cls: type[_T], data: bytes, n_units: int) -> _T:
        """
        Rebuild a term from the output of `to_bytes`.

        Only term file input needs this hook. A subclass without file input can omit it, so
        the hook is not abstract.

        Args:
            data: The bytes from `to_bytes`.
            n_units: The number of units on which the term is defined.

        Returns:
            The rebuilt term.

        Raises:
            NotImplementedError: If the subclass does not override this method.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement from_bytes, term I/O is unavailable for it"
        )


# the term type an `AbstractTermSum` collects.
TermT = TypeVar("TermT", bound=AbstractTerm)


class AbstractTermSum(ABC, Generic[TermT]):
    """
    An abstract linear combination of monomials with complex coefficients.

    `PauliTermSum` and `MajoranaTermSum` are examples. The base class declares no
    constructor. `AbstractPropagator` builds a result with `term_sum_type(term_map)`.
    Thus, a custom result type must accept a mapping from terms to coefficients as its
    first argument.
    """

    @abstractmethod
    def add(self, term: TermT, coeff: complex) -> None:
        """
        Add a term with a coefficient to the sum.

        Args:
            term: The term to add.
            coeff: The coefficient of the term.
        """

    @abstractmethod
    def scale(self, factor: complex) -> None:
        """
        Multiply every coefficient by a factor in place.

        Args:
            factor: The factor.
        """

    @abstractmethod
    def merge(self, other: AbstractTermSum[TermT]) -> None:
        """
        Add all terms of another sum to this sum in place.

        Args:
            other: The sum to add.
        """

    @abstractmethod
    def truncate(self, policy: object | Sequence[object] | TruncationPolicy | None) -> None:
        """
        Remove terms in place according to a truncation policy.

        Args:
            policy: A truncator, a sequence of truncators, a `TruncationPolicy`, or
                None. `resolve_truncation` lists the accepted forms.
        """

    @abstractmethod
    def items(self) -> list[tuple[TermT, complex]]:
        """
        Return a list of monomial and coefficient pairs.
        """
