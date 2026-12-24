"""
Sized bitmasks used by basis definitions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import overload


@dataclass(frozen=True, init=False)
class BitMask:
    """
    An unsigned bitmask whose logical width includes leading zeros.

    Bit 0 is the least significant bit. Operations between two masks need equal widths.
    """

    value: int
    """
    The unsigned integer value of the mask.
    """
    n_bits: int
    """
    The logical width in bits.
    """

    def __init__(self, value: int | str = 0, *, n_bits: int | None = None) -> None:
        """
        Construct a mask from an integer or a binary string.

        Args:
            value: A nonnegative integer or a string of zeros and ones.
            n_bits: The logical width. A binary string sets it to the string length
                when it is None.

        Raises:
            ValueError: If a string is empty or has other characters, if `n_bits` is
                missing or negative, or if `value` does not fit in `n_bits`.
            TypeError: If `value` is not an integer or a string.
        """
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

    def _binary(self, other: BitMask | int, operation: Callable[[int, int], int]) -> BitMask:
        if isinstance(other, BitMask):
            if self.n_bits != other.n_bits:
                raise ValueError("bitmask widths differ")
            other = other.value
        if not isinstance(other, int) or other < 0:
            raise TypeError("expected an unsigned integer or a BitMask")
        return BitMask(operation(self.value, other) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    @property
    def bits(self) -> BitMask:
        """
        The mask itself, for state overlap methods.
        """
        return self

    def __and__(self, other: BitMask | int) -> BitMask:
        return self._binary(other, int.__and__)

    def __or__(self, other: BitMask | int) -> BitMask:
        return self._binary(other, int.__or__)

    def __xor__(self, other: BitMask | int) -> BitMask:
        return self._binary(other, int.__xor__)

    __rand__ = __and__
    __ror__ = __or__
    __rxor__ = __xor__

    def __invert__(self) -> BitMask:
        return BitMask(self.value ^ ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def __lshift__(self, count: int) -> BitMask:
        return BitMask((self.value << count) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def __rshift__(self, count: int) -> BitMask:
        return BitMask(self.value >> count, n_bits=self.n_bits)

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> BitMask: ...

    def __getitem__(self, index: int | slice) -> int | BitMask:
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

    def count(self) -> int:
        """
        Return the number of set bits.
        """
        return self.value.bit_count()

    def any(self) -> bool:
        """
        Return True if any bit is set.
        """
        return self.value != 0

    def to_int(self) -> int:
        """
        Return the unsigned integer value.
        """
        return self.value

    def prefix_parity(self) -> BitMask:
        """
        Return the exclusive prefix parity of the mask.

        Bit `i` of the result is the parity of all bits below bit `i`.
        """
        value = self.value
        shift = 1
        while shift < self.n_bits:
            value ^= value << shift
            shift *= 2
        return BitMask((value << 1) & ((1 << self.n_bits) - 1), n_bits=self.n_bits)

    def interleave(self, other: BitMask) -> BitMask:
        """
        Place this mask in the even positions and the other mask in the odd positions.

        Args:
            other: The mask for the odd positions.

        Returns:
            A mask with twice the width.

        Raises:
            ValueError: If the two masks have different widths.
        """
        if self.n_bits != other.n_bits:
            raise ValueError("bitmask widths differ")
        value = sum(
            (((self.value >> i) & 1) << (2 * i)) | (((other.value >> i) & 1) << (2 * i + 1))
            for i in range(self.n_bits)
        )
        return BitMask(value, n_bits=2 * self.n_bits)

    def subsets(self) -> Iterator[BitMask]:
        """
        Iterate over all submasks, including zero.

        Yields:
            Each submask, from this mask down to zero.
        """
        subset = self.value
        while True:
            yield BitMask(subset, n_bits=self.n_bits)
            if subset == 0:
                break
            subset = (subset - 1) & self.value
