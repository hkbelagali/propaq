"""
Operator terms and expansions defined by ordinary Python methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import ItemsView, Iterator, Mapping
from numbers import Number
from os import PathLike
from typing import Any, Literal, Self, TypeAlias

from .bits import BitMask

#: Anything `Expansion` accepts as its ``terms`` argument.
ExpansionLike: TypeAlias = "Basis | Expansion | Mapping[Basis, complex] | int"


def _require_basis_type(basis: object) -> type[Basis]:
    """
    Return a basis class or reject an object outside the nominal family.

    Raises:
        TypeError: If `basis` is not a `Basis` subclass.
    """
    if not isinstance(basis, type) or not issubclass(basis, Basis):
        raise TypeError("basis must be a Basis subclass")
    return basis


def _probe_property(descriptor: property, probe: object, n_units: int) -> Any:
    """
    Read a layout property of a term that has only `n_units` set.

    Raises:
        TypeError: If the property has no getter.
    """
    if descriptor.fget is None:
        raise TypeError("a layout property needs a getter")
    object.__setattr__(probe, "n_units", n_units)
    return descriptor.fget(probe)


class Basis(ABC):
    """
    Define the bit layout, algebra, overlap, and gate action of an operator basis.

    Subclass this class to add a basis. A subclass must implement `n_bits`, `product`,
    `adjoint`, `weight`, `overlap`, and `conjugate`. The compiler lowers these methods
    to native code. Terms are immutable.
    """

    coefficient_dtype = "complex128"
    """
    The default coefficient storage type of the basis.
    """
    clifford_frame = False
    """
    Whether the basis supports the Clifford frame.
    """

    bits: BitMask
    """
    The term key, as a sized bitmask.
    """

    n_units: int
    """
    The number of units on which the term is defined. A unit is a qubit, mode, or site.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "coefficient_dtype" not in cls.__dict__ and any(
            callable(value) or isinstance(value, property) for value in cls.__dict__.values()
        ):
            cls.coefficient_dtype = "complex128"
        if "clifford_frame" not in cls.__dict__ and any(
            callable(value) or isinstance(value, property) for value in cls.__dict__.values()
        ):
            cls.clifford_frame = False

    def __init__(self, bits: int | BitMask, *, n_units: int | None = None) -> None:
        """
        Construct a term from its key.

        Args:
            bits: A sized `BitMask`, or an integer mask that needs `n_units`.
            n_units: The number of units. A sized bitmask sets it by its width.

        Raises:
            ValueError: If the width or `n_units` does not agree with the basis layout.
        """
        width = type(self).bits_per_unit()
        if isinstance(bits, BitMask):
            if bits.n_bits % width:
                raise ValueError("bitmask width is not a whole number of units")
            inferred = bits.n_bits // width
            if n_units is not None and n_units != inferred:
                raise ValueError("n_units disagrees with the sized bitmask")
            n_units = inferred
        elif n_units is None:
            raise ValueError("integer masks require keyword-only n_units. Use BitMask to infer it")
        if not isinstance(n_units, int) or isinstance(n_units, bool) or n_units < 1:
            raise ValueError("n_units must be a positive integer")
        if width * n_units > 4096:
            raise ValueError("the backend supports at most 4096 bits per term")
        object.__setattr__(self, "n_units", n_units)
        if self.n_bits != width * n_units:
            raise ValueError("n_bits must be a constant times n_units at this system size")
        object.__setattr__(
            self, "bits", bits if isinstance(bits, BitMask) else BitMask(bits, n_bits=self.n_bits)
        )

    @property
    @abstractmethod
    def n_bits(self) -> int:
        """
        The width of the term key in bits, as a constant multiple of `n_units`.
        """

    @abstractmethod
    def product(self, other: Self) -> Self | Expansion | Literal[0]:
        """
        Multiply this term by another term in the same basis.

        Args:
            other: The right operand.

        Returns:
            The product as a term or an expansion, or zero.
        """

    @abstractmethod
    def adjoint(self) -> Self | Expansion:
        """
        Return the Hermitian conjugate of this term.
        """

    @abstractmethod
    def weight(self) -> int:
        """
        Return the truncation weight of this term.
        """

    @abstractmethod
    def overlap(self, state: BitMask) -> complex:
        """
        Return the diagonal matrix element in a computational state.

        Args:
            state: The packed bits of the reference state.
        """

    @abstractmethod
    def conjugate(self, generator: Self, angle: float) -> Self | Expansion:
        """
        Return this term conjugated by a rotation in the Heisenberg picture.

        Args:
            generator: The generator of the rotation.
            angle: The rotation angle in radians.
        """

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("basis terms are immutable")

    @classmethod
    def bits_per_unit(cls) -> int:
        """
        Return the number of key bits for each unit.

        The method reads this number from the `n_bits` property.

        Raises:
            TypeError: If `n_bits` is not a property.
            ValueError: If `n_bits` is not a positive constant multiple of `n_units`.
        """
        descriptor = getattr(cls, "n_bits", None)
        if not isinstance(descriptor, property):
            raise TypeError(f"{cls.__name__} must define an n_bits property")
        probe = object.__new__(cls)
        values: list[Any] = [_probe_property(descriptor, probe, n) for n in (0, 1, 2, 3, 65)]
        b = values[1]
        if (
            not isinstance(b, int)
            or isinstance(b, bool)
            or b < 1
            or values != [0, b, 2 * b, 3 * b, 65 * b]
        ):
            raise ValueError("n_bits must be a positive constant times self.n_units")
        return b

    @property
    def n_state_bits(self) -> int:
        """
        The width of a packed computational reference state in bits.
        """
        return self.n_units

    @classmethod
    def state_bits_per_unit(cls) -> int:
        """
        Return the number of reference state bits for each unit.

        The method reads this number from the `n_state_bits` property.

        Raises:
            TypeError: If `n_state_bits` is not a property.
            ValueError: If the width is not uniform or is larger than `bits_per_unit`.
        """
        descriptor = getattr(cls, "n_state_bits", None)
        if not isinstance(descriptor, property):
            raise TypeError("n_state_bits must be a property")
        probe = object.__new__(cls)
        values: list[Any] = [_probe_property(descriptor, probe, n) for n in (0, 1, 2, 3, 65)]
        width = values[1]
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or not 1 <= width <= cls.bits_per_unit()
            or values != [n * width for n in (0, 1, 2, 3, 65)]
        ):
            raise ValueError("n_state_bits must be a uniform width no larger than n_bits")
        return width

    @classmethod
    def validate_initial_state(cls, state: int, n_units: int) -> None:
        """
        Check the width and type of a packed reference state.

        Bases with unused local digits must also check those digits.

        Args:
            state: The packed reference-state integer.
            n_units: The number of basis units.

        Raises:
            ValueError: If the state is not a nonnegative integer of the required width.
        """
        if (
            not isinstance(state, int)
            or isinstance(state, bool)
            or state < 0
            or state.bit_length() > n_units * cls.state_bits_per_unit()
        ):
            raise ValueError("initial_state must fit in the system's units")

    def with_bits(self, bits: int | BitMask) -> Self:
        """
        Construct another term with the same basis and system size.

        Args:
            bits: The key of the new term.

        Returns:
            The new term.

        Raises:
            ValueError: If `bits` does not fit the system size.
        """
        return type(self)(bits, n_units=self.n_units)

    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """
        Return local matrix labels in site order and an overall scalar.
        """
        width = type(self).bits_per_unit()
        mask = (1 << width) - 1
        return tuple((self.bits.value >> (width * site)) & mask for site in range(self.n_units)), 1

    def __hash__(self) -> int:
        return hash((type(self), self.bits, self.n_units))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Basis)
            and type(self) is type(other)
            and self.n_units == other.n_units
            and self.bits == other.bits
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(bits={self.bits.value:#x}, n_units={self.n_units})"

    def __add__(self, other: ExpansionLike) -> Expansion:
        return Expansion(self) + other

    def __radd__(self, other: ExpansionLike) -> Expansion:
        return Expansion(self) + other

    def __sub__(self, other: ExpansionLike) -> Expansion:
        return Expansion(self) - other

    def __neg__(self) -> Expansion:
        return Expansion(self) * -1

    def __mul__(self, scalar: complex) -> Expansion:
        return Expansion(self) * scalar

    __rmul__ = __mul__

    @classmethod
    def compile(cls, *, surrogate: bool = False, clifford_frame: bool = False) -> Any:
        """
        Compile and cache the LLVM kernels of this basis.

        Args:
            surrogate: Whether to compile the symbolic kernels.
            clifford_frame: Whether to compile the Clifford frame kernels.

        Returns:
            The compiled module. Its interface is dynamic.

        Raises:
            BasisCompileError: If the compiler does not support a method of the basis.
        """
        from .compiler.build import build

        return build(cls, surrogate=surrogate, clifford_frame=clifford_frame)

    @classmethod
    def ir(cls) -> Any:
        """
        Return a verified xDSL module without lowering to machine code.

        Raises:
            BasisCompileError: If the compiler does not support a method of the basis.
        """
        from .compiler import compile_basis

        return compile_basis(cls)

    @classmethod
    def load_terms(cls, filename: str | PathLike[str]) -> Expansion:
        """
        Load an expansion from a term file written for this basis.

        Args:
            filename: The path of the term file.

        Returns:
            The loaded expansion.
        """
        from propaq.propagators._backend import from_backend

        terms = cls.compile().TermSum.from_file(str(filename))
        return from_backend(terms, cls, terms.n_units)

    @classmethod
    def stream_terms(cls, filename: str | PathLike[str]) -> Iterator[tuple[Self, complex]]:
        """
        Read terms lazily from a compressed term file.

        Args:
            filename: The path of the term file.

        Yields:
            Each term and its coefficient.
        """
        for term, coeff in cls.compile().TermStreamer.from_file(str(filename)):
            bits = sum(word << (64 * i) for i, word in enumerate(term.words))
            yield cls(bits, n_units=term.n_units), coeff


class Expansion:
    """
    A sparse linear combination of terms of one basis and system size.
    """

    terms: dict[Basis, complex]
    """
    The nonzero coefficient of each term.
    """

    basis: type[Basis] | None
    """
    The basis class of the terms, or None for an empty expansion without a basis.
    """

    n_units: int | None
    """
    The system size, or None for an empty expansion without a size.
    """

    def __init__(
        self,
        terms: ExpansionLike = 0,
        *,
        basis: type[Basis] | None = None,
        n_units: int | None = None,
    ) -> None:
        """
        Construct an expansion and validate its basis and size.

        Args:
            terms: A term, an expansion, a mapping from terms to coefficients, or zero.
            basis: The basis class. Terms set it when it is None.
            n_units: The system size. Terms set it when it is None.

        Raises:
            TypeError: If `basis`, `terms`, or a term key has an unsupported type.
            ValueError: If a size is invalid or the requested and inferred spaces differ.
        """
        if basis is not None:
            _require_basis_type(basis)
        if n_units is not None and (
            not isinstance(n_units, int) or isinstance(n_units, bool) or n_units < 1
        ):
            raise ValueError("n_units must be a positive integer")
        source: Any = terms
        if isinstance(terms, Basis):
            source = {terms: 1}
        elif isinstance(terms, Expansion):
            if basis is not None and terms.basis is not None and basis is not terms.basis:
                raise ValueError("cannot change an expansion's basis")
            if n_units is not None and terms.n_units is not None and n_units != terms.n_units:
                raise ValueError("cannot change an expansion's system size")
            basis = terms.basis if basis is None else basis
            n_units = terms.n_units if n_units is None else n_units
            source = terms.terms
        elif isinstance(terms, Number) and terms == 0:
            source = {}
        if not hasattr(source, "items"):
            raise TypeError("expected a term, an expansion, a term mapping, or zero")
        self.terms = {}
        for term, coeff in source.items():
            if not isinstance(term, Basis):
                raise TypeError("expansion keys must be basis terms")
            if basis is None:
                basis = type(term)
            if n_units is None:
                n_units = term.n_units
            if type(term) is not basis or term.n_units != n_units:
                raise ValueError("all terms must have the same basis and system size")
            if coeff != 0:
                self.terms[term] = complex(coeff)
        self.basis, self.n_units = basis, n_units

    def items(self) -> ItemsView[Basis, complex]:
        """
        Return a view of the terms and their coefficients.
        """
        return self.terms.items()

    def __len__(self) -> int:
        return len(self.terms)

    def _space_with(self, other: Expansion) -> tuple[type[Basis] | None, int | None]:
        """
        Combine compatible space metadata while filling unknown fields.
        """
        if self.basis is not None and other.basis is not None and self.basis is not other.basis:
            raise ValueError("cannot combine different bases or system sizes")
        if self.n_units is not None and other.n_units is not None and self.n_units != other.n_units:
            raise ValueError("cannot combine different bases or system sizes")
        return (
            self.basis if self.basis is not None else other.basis,
            self.n_units if self.n_units is not None else other.n_units,
        )

    def __add__(self, other: ExpansionLike) -> Expansion:
        other = Expansion(other)
        basis, n = self._space_with(other)
        terms = dict(self.terms)
        for term, coeff in other.items():
            terms[term] = terms.get(term, 0) + coeff
        return Expansion(terms, basis=basis, n_units=n)

    __radd__ = __add__

    def __sub__(self, other: ExpansionLike) -> Expansion:
        return self + -Expansion(other)

    def __neg__(self) -> Expansion:
        return self * -1

    def __mul__(self, scalar: complex) -> Expansion:
        if not isinstance(scalar, Number):
            return NotImplemented
        return Expansion(
            {t: c * scalar for t, c in self.items()}, basis=self.basis, n_units=self.n_units
        )

    __rmul__ = __mul__

    def product(self, other: ExpansionLike) -> Expansion:
        """
        Multiply this expansion by another expansion.

        Args:
            other: The right operand.

        Returns:
            The sum of the products of all term pairs.

        Raises:
            ValueError: If the two operands have different bases or system sizes.
        """
        other = Expansion(other)
        basis, n_units = self._space_with(other)
        result = Expansion(basis=basis, n_units=n_units)
        for a, ca in self.items():
            for b, cb in other.items():
                result = result + ca * cb * Expansion(a.product(b))
        return result

    def adjoint(self) -> Expansion:
        """
        Return the Hermitian conjugate of this expansion.
        """
        result = Expansion(basis=self.basis, n_units=self.n_units)
        for term, coeff in self.items():
            result = result + coeff.conjugate() * Expansion(term.adjoint())
        return result

    def save(self, filename: str | PathLike[str]) -> None:
        """
        Save this expansion to a compressed term file.

        Args:
            filename: The path of the term file.

        Raises:
            ValueError: If the expansion is empty and has no basis.
        """
        from propaq.propagators._backend import to_backend

        if self.basis is None:
            raise ValueError("an empty expansion needs a basis and system size")
        to_backend(self, self.basis.compile()).save(str(filename))
