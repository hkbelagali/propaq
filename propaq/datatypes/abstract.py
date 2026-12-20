"""Abstract base classes for propaq's operator-basis representation."""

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
    """Abstract monomial datatype with PauliString and MajoranaMonomial examples.

    A subclass must implement the abstract members. Two hooks are optional by
    design and have concrete defaults. `dagger` assumes a Hermitian term. `from_bytes`
    is only needed for term file I/O, so it raises `NotImplementedError` until a
    subclass overrides it.
    """

    @property
    @abstractmethod
    def weight(self) -> int:
        """Number of non-identity single-site operators in the term."""

    @property
    @abstractmethod
    def n_units(self) -> int:
        """Number of qubits, modes, qudits, or other single-site units this term is defined on."""

    @abstractmethod
    def commutes_with(self: _T, other: _T) -> bool:
        """Return True if the term commutes with *other*, False otherwise."""

    @abstractmethod
    def to_bytes(self) -> bytes:
        """Serialize the term to bytes."""

    @abstractmethod
    def __matmul__(self: _T, other: _T) -> tuple[complex, _T]:
        """Multiply two terms and return `(phase, product_term)`."""

    @abstractmethod
    def __hash__(self) -> int:
        """Hash consistent for terms that are equal modulo phase."""

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Equality modulo phase."""

    @abstractmethod
    def trace_with_diag_state(self, diag_state: DiagState) -> complex:
        r"""Return the diagonal expectation \(\langle f | T | f \rangle\) in a basis state.

        Arguments:
            diag_state: The reference state. Both `PauliString` and
                `MajoranaMonomial` accept an integer bitmask.
        """

    def dagger(self: _T) -> tuple[complex, _T]:
        """Return the Hermitian conjugate, as a (phase, term) pair.

        The default assumes a Hermitian term and returns ``(1, self)``. Override
        this for a basis whose elements are not self-adjoint, for example a qudit
        Weyl string.
        """
        return (1 + 0j, self)

    @property
    def words(self) -> list[int]:
        """This term's key as little-endian 64-bit words.

        A key-aware noise model (`damping_factor_term`) reads this value as
        ``words``. The default packs `to_bytes` into 64-bit little-endian
        words and zero-pads the final word. Override it if your basis has a
        more natural word layout.
        """
        data = self.to_bytes()
        if not data:
            return [0]
        padded = data + b"\x00" * (-len(data) % 8)
        return list(struct.unpack(f"<{len(padded) // 8}Q", padded))

    @classmethod
    def from_bytes(cls: type[_T], data: bytes, n_units: int) -> _T:
        """Rebuild a term from `to_bytes` output. This is the inverse of `to_bytes`.

        Only the ``filename=`` term I/O of `AbstractPropagator` needs this hook.
        A subclass without file I/O can leave it out. The hook is therefore not
        abstract.

        Arguments:
            data: The bytes produced by `to_bytes`.
            n_units: The number of units (qubits, modes, qudits, ...) the term
                is defined on.

        Raises:
            NotImplementedError: Unless a subclass overrides it.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement from_bytes, term I/O is unavailable for it"
        )


# the term type an `AbstractTermSum` collects.
TermT = TypeVar("TermT", bound=AbstractTerm)


class AbstractTermSum(ABC, Generic[TermT]):
    """Abstract container for a linear combination of monomials with complex coefficients.

    Concrete examples include MajoranaTermSum and PauliTermSum. The base class
    declares no constructor. `AbstractPropagator` builds its result with
    ``term_sum_type(term_map)``, so a custom term sum that serves as a result
    type accepts a mapping from terms to coefficients as its first argument.
    """

    @abstractmethod
    def add(self, term: TermT, coeff: complex) -> None:
        """Add *coeff* * *term* to the sum."""

    @abstractmethod
    def scale(self, factor: complex) -> None:
        """Multiply every coefficient by *factor* in-place."""

    @abstractmethod
    def merge(self, other: AbstractTermSum[TermT]) -> None:
        """Add all terms from *other* into this sum."""

    @abstractmethod
    def truncate(self, policy: object | Sequence[object] | TruncationPolicy | None) -> None:
        """Remove terms according to *policy*."""

    @abstractmethod
    def items(self) -> list[tuple[TermT, complex]]:
        """Return a list of (monomial, coefficient) pairs."""
