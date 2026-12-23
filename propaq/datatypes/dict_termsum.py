"""
A dictionary-based term sum for operator bases that Python defines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, TypeVar, cast

from propaq.datatypes.abstract import AbstractTerm, AbstractTermSum
from propaq.datatypes.term_io import load_terms, save_terms
from propaq.truncation._apply import ResolvedTruncation, resolve_truncation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from propaq._rust_core import TruncationPolicy

TermT = TypeVar("TermT", bound=AbstractTerm)


class DictTermSum(AbstractTermSum[TermT]):
    """
    A dictionary-based sum of basis terms with complex coefficients.

    The class implements `AbstractTermSum`. A new operator basis only needs an
    `AbstractTerm` subclass. To load terms from a file without a `term_type` argument,
    set the `term_type` attribute in a subclass.

    ```python
    class WeylTermSum(DictTermSum[WeylString]):
        term_type = WeylString
    ```
    """

    term_type: ClassVar[type[AbstractTerm] | None] = None
    """
    The `AbstractTerm` subclass that `from_file` uses by default, or None.
    """

    def __init__(self, terms: Mapping[TermT, complex] | None = None) -> None:
        """
        Construct a term sum from an optional mapping.

        Args:
            terms: The initial mapping from terms to coefficients.
        """
        self._terms: dict[TermT, complex] = dict(terms) if terms else {}

    def add(self, term: TermT, coeff: complex) -> None:
        """
        Add a term with a coefficient, or add to the coefficient of an existing term.

        Args:
            term: The term to add.
            coeff: The coefficient of the term.
        """
        self._terms[term] = self._terms.get(term, 0j) + coeff

    def scale(self, factor: complex) -> None:
        """
        Multiply every coefficient by a factor in place.

        Args:
            factor: The factor.
        """
        for term in self._terms:
            self._terms[term] *= factor

    def merge(self, other: AbstractTermSum[TermT]) -> None:
        """
        Add all terms of another sum to this sum in place.

        Args:
            other: The sum to add.
        """
        for term, coeff in other.items():
            self.add(term, coeff)

    def truncate(self, policy: object | Sequence[object] | TruncationPolicy | None) -> None:
        """
        Remove terms in place according to a truncation policy.

        Args:
            policy: A truncator, a sequence of truncators, a `TruncationPolicy`, or
                None. `resolve_truncation` lists the accepted forms.

        Raises:
            TypeError: If `policy` has an unsupported form.
        """
        cutoff = ResolvedTruncation.from_truncators(resolve_truncation(policy))
        self._terms = {
            term: coeff for term, coeff in self._terms.items() if cutoff.admits(term.weight, coeff)
        }

    def items(self) -> list[tuple[TermT, complex]]:
        """
        Return a list of term and coefficient pairs.
        """
        return list(self._terms.items())

    def copy(self) -> DictTermSum[TermT]:
        """
        Return a shallow copy of this term sum.
        """
        return type(self)(dict(self._terms))

    def norm_squared(self) -> float:
        """
        Return the sum of the squared coefficient magnitudes.
        """
        return sum(abs(coeff) ** 2 for coeff in self._terms.values())

    def save(self, path: str) -> None:
        """
        Save this term sum to a gzip-compressed binary file.

        Args:
            path: The path of the output file.

        Raises:
            ValueError: If a coefficient is not real, or if the terms differ in system
                size or byte length.
        """
        save_terms(self._terms.items(), path)

    @classmethod
    def from_file(cls, path: str, term_type: type[TermT] | None = None) -> DictTermSum[TermT]:
        """
        Load a term sum from a gzip-compressed binary file.

        Args:
            path: The path of a file from `save` or from the `filename` argument of a
                propagator.
            term_type: The `AbstractTerm` subclass of the keys. The class attribute
                `term_type` applies when this argument is None.

        Returns:
            The loaded term sum.

        Raises:
            TypeError: If neither `term_type` nor the class attribute is set.
            ValueError: If the file is corrupt or has an unsupported format.
        """
        resolved = term_type or cls.term_type
        if resolved is None:
            raise TypeError(
                f"{cls.__name__}.from_file needs a term_type, either passed "
                "directly or set as a class attribute"
            )

        return cls(load_terms(cast("type[TermT]", resolved), path))

    @classmethod
    def hermitian(cls, term: TermT, coeff: complex = 1.0) -> DictTermSum[TermT]:
        r"""
        Build a Hermitian observable from one term.

        The observable is \(\tfrac{1}{2}(c B + \bar{c} B^\dagger)\).

        Args:
            term: The basis term \(B\).
            coeff: The coefficient \(c\).

        Returns:
            The Hermitian term sum.
        """
        out = cls({term: 0.5 * coeff})
        phase, dagger = term.dagger()
        out.add(dagger, 0.5 * complex(coeff).conjugate() * phase)
        return out

    def __len__(self) -> int:
        """
        Return the number of distinct terms.
        """
        return len(self._terms)

    def __getitem__(self, term: TermT) -> complex:
        """
        Return the coefficient of a term, or 0 if the term is absent.
        """
        return self._terms.get(term, 0j)

    def __setitem__(self, term: TermT, coeff: complex) -> None:
        """
        Set the coefficient of a term and replace any existing value.
        """
        self._terms[term] = coeff

    def __repr__(self) -> str:
        """
        Return a short representation with the number of terms.
        """
        return f"{type(self).__name__}({len(self._terms)} terms)"
