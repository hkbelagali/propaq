"""
LLVM bitmask operations whose logical widths may be SSA values.
"""

from abc import ABC, abstractmethod
from typing import Any

from .llvm import _Bits


class DynamicBitMasks(ABC):
    """
    Keep logical-width semantics within fixed physical word storage.

    This class is a mixin for subclasses of the batch emitter. It replaces the checks that
    need compile-time widths with run-time checks. A run-time check reports a failure through
    the native runtime API, so each concrete emitter must provide `_api_call`.
    """

    @abstractmethod
    def _api_call(self, builder: Any, index: int, args: list[Any]) -> Any:
        """
        Call the runtime API field `index` and return the LLVM call result.

        Args:
            builder: Active llvmlite IR builder.
            index: Position of the field in the native runtime API table.
            args: LLVM values passed after the runtime context pointer.
        """

    def _width_value(self, width):
        return self._c(self.i64, width) if isinstance(width, int) else width

    def _fail_when(self, builder, condition, code=1):
        with builder.if_then(condition):
            self._api_call(builder, 20, [self._c(self.i32, code)])

    def _compatible_widths(self, builder, left, right):
        condition = builder.icmp_unsigned("!=", self._width_value(left), self._width_value(right))
        self._fail_when(builder, condition, 2)

    def _mask_tail(self, builder, bits):
        if isinstance(bits.width, int) and bits.width == 0:
            return _Bits(tuple(self._c(self.i64, 0) for _ in bits.words), 0)
        if isinstance(bits.width, int) and 0 <= bits.width <= self.word_count * 64:
            return super()._mask_tail(builder, bits)
        width = self._width_value(bits.width)
        zero, capacity = self._c(self.i64, 0), self._c(self.i64, self.word_count * 64)
        negative = builder.icmp_signed("<", width, zero)
        oversized = builder.icmp_unsigned(">", width, capacity)
        self._fail_when(builder, builder.or_(negative, oversized), 3)
        width = builder.select(negative, zero, builder.select(oversized, capacity, width))
        words = []
        for index, word in enumerate(bits.words):
            remaining = builder.sub(width, self._c(self.i64, index * 64))
            active = builder.icmp_signed(">", remaining, zero)
            full = builder.icmp_signed(">=", remaining, self._c(self.i64, 64))
            shift = builder.and_(remaining, self._c(self.i64, 63))
            partial = builder.sub(builder.shl(self._c(self.i64, 1), shift), self._c(self.i64, 1))
            mask = builder.select(full, self._c(self.i64, -1), partial)
            mask = builder.select(active, mask, zero)
            words.append(builder.and_(word, mask))
        return _Bits(tuple(words), width)

    def _select_word(self, builder, words, index):
        result = self._c(self.i64, 0)
        for position, word in enumerate(words):
            selected = builder.icmp_unsigned("==", index, self._c(self.i64, position))
            result = builder.select(selected, word, result)
        return result

    def _shift(self, builder, bits, count, left):
        if isinstance(count, int) and isinstance(bits.width, int) and count >= 0:
            return super()._shift(builder, bits, count, left)
        count = self._width_value(count)
        negative = builder.icmp_signed("<", count, self._c(self.i64, 0))
        self._fail_when(builder, negative, 4)
        count = builder.select(negative, self._c(self.i64, 0), count)
        whole = builder.lshr(count, self._c(self.i64, 6))
        part = builder.and_(count, self._c(self.i64, 63))
        complement = builder.and_(builder.neg(part), self._c(self.i64, 63))
        nonzero = builder.icmp_unsigned("!=", part, self._c(self.i64, 0))
        words = []
        for position in range(self.word_count):
            index = self._c(self.i64, position)
            index = builder.sub(index, whole) if left else builder.add(index, whole)
            word = self._select_word(builder, bits.words, index)
            value = builder.shl(word, part) if left else builder.lshr(word, part)
            adjacent = (
                builder.sub(index, self._c(self.i64, 1))
                if left
                else builder.add(index, self._c(self.i64, 1))
            )
            word = self._select_word(builder, bits.words, adjacent)
            carry = builder.lshr(word, complement) if left else builder.shl(word, complement)
            carry = builder.select(nonzero, carry, self._c(self.i64, 0))
            words.append(builder.or_(value, carry))
        return self._mask_tail(builder, _Bits(tuple(words), bits.width))

    def _slice(self, builder, source, start, stop, step):
        """
        Slice bits, with run-time bounds checks if any operand is an SSA value.
        """
        if (
            isinstance(source.width, int)
            and all(isinstance(v, int) for v in (start, stop, step))
            and step > 0
        ):
            return super()._slice(builder, source, start, stop, step)
        width = self._width_value(source.width)
        zero, one = self._c(self.i64, 0), self._c(self.i64, 1)
        step = self._width_value(step)
        invalid = builder.icmp_signed("<=", step, zero)
        self._fail_when(builder, invalid, 5)
        step = builder.select(invalid, one, step)

        def bound(value):
            value = self._width_value(value)
            value = builder.select(
                builder.icmp_signed("<", value, zero), builder.add(width, value), value
            )
            value = builder.select(builder.icmp_signed("<", value, zero), zero, value)
            return builder.select(builder.icmp_signed(">", value, width), width, value)

        start, stop = bound(start), bound(stop)
        length = builder.sub(stop, start)
        positive = builder.icmp_signed(">", length, zero)
        dividend = builder.select(positive, builder.sub(length, one), zero)
        result_width = builder.select(
            positive, builder.add(builder.udiv(dividend, step), one), zero
        )
        function, entry = builder.function, builder.block
        header = function.append_basic_block("slice.header")
        body = function.append_basic_block("slice.body")
        after = function.append_basic_block("slice.exit")
        builder.branch(header)
        builder.position_at_end(header)
        index = builder.phi(self.i64, name="slice.index")
        index.add_incoming(zero, entry)
        accumulated = [
            builder.phi(self.i64, name=f"slice.word.{j}") for j in range(self.word_count)
        ]
        for word in accumulated:
            word.add_incoming(zero, entry)
        builder.cbranch(builder.icmp_unsigned("<", index, result_width), body, after)
        builder.position_at_end(body)
        source_index = builder.add(start, builder.mul(index, step))
        source_word = self._select_word(
            builder, source.words, builder.lshr(source_index, self._c(self.i64, 6))
        )
        bit = builder.and_(
            builder.lshr(source_word, builder.and_(source_index, self._c(self.i64, 63))), one
        )
        target_word = builder.lshr(index, self._c(self.i64, 6))
        target_bit = builder.shl(bit, builder.and_(index, self._c(self.i64, 63)))
        updated = [
            builder.or_(
                word,
                builder.select(
                    builder.icmp_unsigned("==", target_word, self._c(self.i64, j)), target_bit, zero
                ),
            )
            for j, word in enumerate(accumulated)
        ]
        next_index, backedge = builder.add(index, one), builder.block
        builder.branch(header)
        index.add_incoming(next_index, backedge)
        for word, new in zip(accumulated, updated, strict=True):
            word.add_incoming(new, backedge)
        builder.position_at_end(after)
        return _Bits(tuple(accumulated), result_width)

    def _interleave(self, builder, left, right):
        self._compatible_widths(builder, left.width, right.width)
        words = []
        for index in range(self.word_count):
            shift = self._c(self.i64, 32 * (index % 2))
            mask = self._c(self.i64, 0xFFFFFFFF)
            a = builder.and_(builder.lshr(left.words[index // 2], shift), mask)
            b = builder.and_(builder.lshr(right.words[index // 2], shift), mask)
            words.append(
                builder.or_(
                    self._spread_even(builder, a),
                    builder.shl(self._spread_even(builder, b), self._c(self.i64, 1)),
                )
            )
        width = (
            left.width * 2
            if isinstance(left.width, int)
            else builder.mul(left.width, self._c(self.i64, 2))
        )
        return self._mask_tail(builder, _Bits(tuple(words), width))
