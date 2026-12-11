"""Operator terms and expansions defined by ordinary Python methods."""

from numbers import Number

from .bits import BitMask


class Basis:
    """Subclass to define bit layout, algebra, overlap, and gate action."""

    coefficient_dtype = "complex128"
    clifford_frame = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "coefficient_dtype" not in cls.__dict__ and any(
            callable(value) or isinstance(value, property) for value in cls.__dict__.values()
        ):
            cls.coefficient_dtype = "complex128"
        if "clifford_frame" not in cls.__dict__ and any(
            callable(value) or isinstance(value, property) for value in cls.__dict__.values()
        ):
            cls.clifford_frame = False

    def __init__(self, bits, *, n_units=None):
        """Construct a term, deriving its size from a sized bitmask when possible."""
        width = type(self).bits_per_unit()
        if isinstance(bits, BitMask):
            if bits.n_bits % width:
                raise ValueError("bitmask width is not a whole number of units")
            inferred = bits.n_bits // width
            if n_units is not None and n_units != inferred:
                raise ValueError("n_units disagrees with the sized bitmask")
            n_units = inferred
        elif n_units is None:
            raise ValueError("integer masks require keyword-only n_units; use BitMask to infer it")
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

    def __setattr__(self, name, value):
        raise AttributeError("basis terms are immutable")

    @classmethod
    def bits_per_unit(cls):
        """Infer the uniform layout from the n_bits property."""
        descriptor = getattr(cls, "n_bits", None)
        if not isinstance(descriptor, property):
            raise TypeError(f"{cls.__name__} must define an n_bits property")
        probe = object.__new__(cls)
        values = []
        for n in (0, 1, 2, 3, 65):
            object.__setattr__(probe, "n_units", n)
            values.append(descriptor.fget(probe))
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
    def n_state_bits(self):
        """Width of a packed computational reference state."""
        return self.n_units

    @classmethod
    def state_bits_per_unit(cls):
        """Infer a uniform reference-state layout bounded by the operator layout."""
        descriptor = getattr(cls, "n_state_bits", None)
        if not isinstance(descriptor, property):
            raise TypeError("n_state_bits must be a property")
        probe = object.__new__(cls)
        values = []
        for n in (0, 1, 2, 3, 65):
            object.__setattr__(probe, "n_units", n)
            values.append(descriptor.fget(probe))
        width = values[1]
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or not 1 <= width <= cls.bits_per_unit()
            or values != [n * width for n in (0, 1, 2, 3, 65)]
        ):
            raise ValueError("n_state_bits must be a uniform width no larger than n_bits")
        return width

    def with_bits(self, bits):
        """Construct another term in the same space."""
        return type(self)(bits, n_units=self.n_units)

    def tensor_product(self):
        """Return local matrix labels in site order and an overall scalar."""
        width = type(self).bits_per_unit()
        mask = (1 << width) - 1
        return tuple((self.bits.value >> (width * site)) & mask for site in range(self.n_units)), 1

    def __hash__(self):
        return hash((type(self), self.bits, self.n_units))

    def __eq__(self, other):
        return (
            type(self) is type(other) and self.n_units == other.n_units and self.bits == other.bits
        )

    def __repr__(self):
        return f"{type(self).__name__}(bits={self.bits.value:#x}, n_units={self.n_units})"

    def __add__(self, other):
        return Expansion(self) + other

    def __radd__(self, other):
        return Expansion(self) + other

    def __sub__(self, other):
        return Expansion(self) - other

    def __neg__(self):
        return -1 * self

    def __mul__(self, scalar):
        return Expansion(self) * scalar

    __rmul__ = __mul__

    @classmethod
    def compile(cls, *, surrogate=False, clifford_frame=False, generic=False):
        """Compile and cache this basis's LLVM kernels."""
        from .compiler.build import build

        return build(cls, surrogate=surrogate, clifford_frame=clifford_frame, generic=generic)

    @classmethod
    def ir(cls):
        """Return a verified xDSL module without lowering to machine code."""
        from .compiler import compile_basis

        return compile_basis(cls)

    @classmethod
    def load_terms(cls, filename):
        """Load an expansion written by this compiled basis."""
        from propaq.propagators._backend import from_backend

        terms = cls.compile().TermSum.from_file(str(filename))
        return from_backend(terms, cls, terms.n_units)

    @classmethod
    def stream_terms(cls, filename):
        """Read terms lazily through the backend's compressed file reader."""
        for term, coeff in cls.compile().TermStreamer.from_file(str(filename)):
            bits = sum(word << (64 * i) for i, word in enumerate(term.words))
            yield cls(bits, n_units=term.n_units), coeff


class Expansion:
    """A sparse linear combination of terms of one basis and system size."""

    def __init__(self, terms=0, *, basis=None, n_units=None):
        """Construct an expansion and validate its basis and size."""
        if isinstance(terms, Basis):
            terms = {terms: 1}
        elif isinstance(terms, Expansion):
            basis, n_units = terms.basis, terms.n_units
            terms = terms.terms
        elif isinstance(terms, Number) and terms == 0:
            terms = {}
        if not hasattr(terms, "items"):
            raise TypeError("expected a term, an expansion, a term mapping, or zero")
        self.terms = {}
        for term, coeff in terms.items():
            if not isinstance(term, Basis):
                raise TypeError("expansion keys must be basis terms")
            if basis is None:
                basis, n_units = type(term), term.n_units
            if type(term) is not basis or term.n_units != n_units:
                raise ValueError("all terms must have the same basis and system size")
            if coeff != 0:
                self.terms[term] = complex(coeff)
        self.basis, self.n_units = basis, n_units

    def items(self):
        """Iterate over terms and coefficients."""
        return self.terms.items()

    def __len__(self):
        return len(self.terms)

    def __add__(self, other):
        other = Expansion(other)
        basis = self.basis or other.basis
        n = self.n_units if self.basis else other.n_units
        if other.basis and (other.basis is not basis or other.n_units != n):
            raise ValueError("cannot combine different bases or system sizes")
        terms = dict(self.terms)
        for term, coeff in other.items():
            terms[term] = terms.get(term, 0) + coeff
        return Expansion(terms, basis=basis, n_units=n)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -Expansion(other)

    def __neg__(self):
        return self * -1

    def __mul__(self, scalar):
        if not isinstance(scalar, Number):
            return NotImplemented
        return Expansion(
            {t: c * scalar for t, c in self.items()}, basis=self.basis, n_units=self.n_units
        )

    __rmul__ = __mul__

    def product(self, other):
        """Distribute basis multiplication over both expansions."""
        other = Expansion(other)
        if (
            self.basis
            and other.basis
            and (self.basis is not other.basis or self.n_units != other.n_units)
        ):
            raise ValueError("cannot multiply different spaces")
        result = Expansion(basis=self.basis or other.basis, n_units=self.n_units or other.n_units)
        for a, ca in self.items():
            for b, cb in other.items():
                result = result + ca * cb * Expansion(a.product(b))
        return result

    def adjoint(self):
        """Conjugate coefficients and apply the basis adjoint."""
        result = Expansion(basis=self.basis, n_units=self.n_units)
        for term, coeff in self.items():
            result = result + coeff.conjugate() * Expansion(term.adjoint())
        return result

    def save(self, filename):
        """Save this expansion using the backend's versioned term format."""
        from propaq.propagators._backend import to_backend

        if self.basis is None:
            raise ValueError("an empty expansion needs a basis and system size")
        to_backend(self, self.basis.compile()).save(str(filename))
