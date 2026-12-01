"""Sized bitmasks used by basis definitions."""

from dataclasses import dataclass


@dataclass(frozen=True, init=False)
class BitMask:
    """An unsigned bitmask whose logical width includes leading zeros."""

    value: int
    n_bits: int

    def __init__(self, value=0, *, n_bits=None):
        """Construct a mask with an explicit logical width or a binary string."""
        if isinstance(value, str):
            if not value or any(c not in "01" for c in value):
                raise ValueError("a bit string must contain only zeros and ones")
            n_bits = len(value) if n_bits is None else n_bits
            value = int(value, 2)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("a bitmask value must be an integer or a binary string")
        if not isinstance(n_bits, int) or isinstance(n_bits, bool) or n_bits < 0:
            raise ValueError("provide a nonnegative logical n_bits")
        if value < 0 or value.bit_length() > n_bits:
            raise ValueError("value does not fit in the logical bitmask width")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "n_bits", n_bits)

    def _binary(self, other, operation):
        if isinstance(other, BitMask):
            if self.n_bits != other.n_bits:
                raise ValueError("bitmask widths differ")
            other = other.value
        if not isinstance(other, int) or other < 0:
            raise TypeError("expected an unsigned integer or a BitMask")
        return BitMask(operation(self.value, other) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    @property
    def bits(self):
        """The mask itself, for state overlap methods."""
        return self

    def __and__(self, other):
        return self._binary(other, int.__and__)

    def __or__(self, other):
        return self._binary(other, int.__or__)

    def __xor__(self, other):
        return self._binary(other, int.__xor__)

    __rand__ = __and__
    __ror__ = __or__
    __rxor__ = __xor__

    def __invert__(self):
        return BitMask(self.value ^ ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def __lshift__(self, count):
        return BitMask((self.value << count) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def __rshift__(self, count):
        return BitMask(self.value >> count, n_bits=self.n_bits)

    def __getitem__(self, index):
        if isinstance(index, int):
            if not 0 <= index < self.n_bits:
                raise IndexError(index)
            return (self.value >> index) & 1
        start, stop, step = index.indices(self.n_bits)
        if step < 1:
            raise ValueError("bitmask slices need a positive step")
        positions = range(start, stop, step)
        value = sum(((self.value >> p) & 1) << i for i, p in enumerate(positions))
        return BitMask(value, n_bits=len(positions))

    def count(self):
        """Count set bits."""
        return self.value.bit_count()

    def any(self):
        """Whether any bit is set."""
        return self.value != 0

    def to_int(self):
        """Return the unsigned integer value."""
        return self.value

    def prefix_parity(self):
        """Exclusive prefix parity across the logical bitmask."""
        value = self.value
        shift = 1
        while shift < self.n_bits:
            value ^= value << shift
            shift *= 2
        return BitMask((value << 1) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def interleave(self, other):
        """Place this mask in even positions and the other in odd positions."""
        if self.n_bits != other.n_bits:
            raise ValueError("bitmask widths differ")
        value = sum(
            (((self.value >> i) & 1) << (2 * i)) | (((other.value >> i) & 1) << (2 * i + 1))
            for i in range(self.n_bits)
        )
        return BitMask(value, n_bits=2 * self.n_bits)

    def subsets(self):
        """Iterate over submasks, including zero."""
        subset = self.value
        while True:
            yield BitMask(subset, n_bits=self.n_bits)
            if subset == 0:
                break
            subset = (subset - 1) & self.value
