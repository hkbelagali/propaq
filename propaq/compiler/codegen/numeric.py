"""
Bounded numeric expansion values between dynamic arena boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import proxy

from xdsl.ir import SSAValue

from propaq.compiler.dialects import (
    EXPANSION,
    TERM,
    function_args,
    opcode,
    operands,
    result_type,
)

from .llvm import _Bits, _Complex, _Term

if TYPE_CHECKING:
    from .lowering import _ProgramEmitter


@dataclass(frozen=True)
class _NumericExpansion:
    """
    Ordered slots with distinct active keys and exact zero for absent terms.
    """

    terms: tuple[tuple[_Term, _Complex], ...]


class _NumericExpansionLowerer:
    """
    Build exact numeric operations while retaining the dynamic arena contract.
    """

    def __init__(self, emitter: _ProgramEmitter, limit: int) -> None:
        # The emitter owns this helper. The reverse reference does not own it.
        self.emitter = proxy(emitter)
        self.limit = limit

    @staticmethod
    def capacity(function: Any, limit: int) -> int | None:
        """
        Bound leaf helpers without expansion arguments or expansion regions.
        """
        if result_type(function) != EXPANSION or any(
            arg.type == EXPANSION for arg in function_args(function)
        ):
            return None
        body = function.body.block
        sizes: dict[SSAValue, int] = {}
        for operation in function.walk():
            if operation.name == "propaq.return" and operation.parent is not body:
                return None
            for value in operation.results:
                if value.type != EXPANSION:
                    continue
                if operation.parent is not body:
                    return None
                op, args = opcode(value), operands(value)
                if op == "promote" or op == "neg" and args[0].type == TERM:
                    bound = 1
                elif op in {"add", "sub"}:
                    if any(arg not in sizes for arg in args):
                        return None
                    bound = sum(sizes[arg] for arg in args)
                elif op in {"mul", "neg"}:
                    source = args[-1]
                    if source not in sizes:
                        return None
                    bound = sizes[source]
                else:
                    return None
                if bound > limit:
                    return None
                sizes[value] = bound
        return max(sizes.values(), default=0) or None

    def _zero(self) -> _Complex:
        e = self.emitter
        return _Complex(e._c(e.double, 0.0), e._c(e.double, 0.0))

    def _scalar(self, builder: Any, value: Any) -> _Complex:
        if isinstance(value, _Complex):
            return value
        e = self.emitter
        return _Complex(e._to_double(builder, value), e._c(e.double, 0.0))

    def _select(self, builder: Any, condition: Any, yes: _Complex, no: _Complex) -> _Complex:
        return _Complex(
            builder.select(condition, yes.real, no.real),
            builder.select(condition, yes.imag, no.imag),
        )

    def _nonzero(self, builder: Any, value: _Complex) -> Any:
        zero = self._zero()
        return builder.or_(
            builder.fcmp_unordered("!=", value.real, zero.real),
            builder.fcmp_unordered("!=", value.imag, zero.imag),
        )

    def _mul(self, builder: Any, left: _Complex, right: _Complex) -> _Complex:
        """
        Match RuntimeScalar multiplication, including exact zero and unit cases.
        """
        e, zero = self.emitter, self._zero()
        left_real = builder.fcmp_ordered("==", left.imag, zero.imag)
        right_real = builder.fcmp_ordered("==", right.imag, zero.imag)
        real_product = builder.fmul(left.real, right.real)
        general = e._complex_mul(builder, left, right)
        result = self._select(
            builder,
            right_real,
            _Complex(real_product, builder.fmul(left.imag, right.real)),
            general,
        )
        result = self._select(
            builder,
            left_real,
            _Complex(real_product, builder.fmul(left.real, right.imag)),
            result,
        )
        result = self._select(
            builder, builder.and_(left_real, right_real), _Complex(real_product, zero.imag), result
        )
        one = e._c(e.double, 1.0)
        right_one = builder.and_(right_real, builder.fcmp_ordered("==", right.real, one))
        left_one = builder.and_(left_real, builder.fcmp_ordered("==", left.real, one))
        result = self._select(builder, right_one, left, result)
        result = self._select(builder, left_one, right, result)
        both_nonzero = builder.and_(self._nonzero(builder, left), self._nonzero(builder, right))
        return self._select(builder, both_nonzero, result, zero)

    def _compact(
        self, builder: Any, terms: tuple[tuple[_Term, _Complex], ...]
    ) -> _NumericExpansion:
        """
        Keep first-key order and retain cancelled slots until the pass ends.
        """
        e = self.emitter
        kept: list[tuple[_Term, _Complex]] = []
        occupied: list[Any] = []
        for term, factor in terms:
            active = self._nonzero(builder, factor)
            for index, (previous, coefficient) in enumerate(kept):
                equal = e._c(e.i1, 1)
                for left, right in zip(previous.bits.words, term.bits.words, strict=True):
                    equal = builder.and_(equal, builder.icmp_unsigned("==", left, right))
                match = builder.and_(active, builder.and_(occupied[index], equal))
                added = _Complex(
                    builder.fadd(coefficient.real, factor.real),
                    builder.fadd(coefficient.imag, factor.imag),
                )
                kept[index] = previous, self._select(builder, match, added, coefficient)
                active = builder.and_(active, builder.not_(match))
            occupied.append(active)
            kept.append((term, self._select(builder, active, factor, self._zero())))
        return _NumericExpansion(tuple(kept))

    def _scale(self, builder: Any, value: _NumericExpansion, factor: _Complex) -> _NumericExpansion:
        # Scaling preserves key uniqueness. Exact zeros remain inactive slots.
        return _NumericExpansion(
            tuple(
                (term, self._mul(builder, factor, coefficient)) for term, coefficient in value.terms
            )
        )

    def _add(
        self, builder: Any, left: _NumericExpansion, right: _NumericExpansion
    ) -> _NumericExpansion:
        # Each input already has distinct active keys. Only cross-input pairs
        # can match. Preserve the original left occupancy during the pass.
        e = self.emitter
        terms = list(left.terms)
        occupied = [self._nonzero(builder, factor) for _term, factor in left.terms]
        for term, factor in right.terms:
            active = self._nonzero(builder, factor)
            for index, present in enumerate(occupied):
                previous, coefficient = terms[index]
                equal = e._c(e.i1, 1)
                for a, b in zip(previous.bits.words, term.bits.words, strict=True):
                    equal = builder.and_(equal, builder.icmp_unsigned("==", a, b))
                match = builder.and_(active, builder.and_(present, equal))
                summed = _Complex(
                    builder.fadd(coefficient.real, factor.real),
                    builder.fadd(coefficient.imag, factor.imag),
                )
                terms[index] = previous, self._select(builder, match, summed, coefficient)
                active = builder.and_(active, builder.not_(match))
            terms.append((term, self._select(builder, active, factor, self._zero())))
        return _NumericExpansion(tuple(terms))

    def aggregate_type(self, capacity: int) -> Any:
        e = self.emitter
        term = e.ir.LiteralStructType([e.ir.ArrayType(e.i64, e.word_count), e.double, e.double])
        return e.ir.ArrayType(term, capacity)

    def pack(self, builder: Any, value: _NumericExpansion, capacity: int) -> Any:
        e = self.emitter
        if len(value.terms) > capacity:
            raise ValueError("numeric helper exceeded its verified slot capacity")
        result = e.ir.Constant(self.aggregate_type(capacity), None)
        for slot, (term, factor) in enumerate(value.terms):
            for word, bits in enumerate(term.bits.words):
                result = builder.insert_value(result, bits, (slot, 0, word))
            result = builder.insert_value(result, factor.real, (slot, 1))
            result = builder.insert_value(result, factor.imag, (slot, 2))
        return result

    def unpack(self, builder: Any, value: Any, capacity: int) -> _NumericExpansion:
        e = self.emitter
        return _NumericExpansion(
            tuple(
                (
                    _Term(
                        _Bits(
                            tuple(
                                builder.extract_value(value, (slot, 0, word))
                                for word in range(e.word_count)
                            ),
                            e.width,
                        )
                    ),
                    _Complex(
                        builder.extract_value(value, (slot, 1)),
                        builder.extract_value(value, (slot, 2)),
                    ),
                )
                for slot in range(capacity)
            )
        )

    def call(
        self, builder: Any, name: str, values: list[Any], args: tuple[Any, ...]
    ) -> _NumericExpansion | None:
        e = self.emitter
        entry = e.numeric_functions.get(name)
        if entry is None:
            return None
        function, capacity = entry
        arguments = [
            e._to_llvm(builder, arg, value) for arg, value in zip(args, values, strict=True)
        ]
        result = builder.call(function, [*arguments, e.current_api, e.current_context])
        return self.unpack(builder, result, capacity)

    def _basis_call(
        self, builder: Any, name: str, terms: tuple[_Term, ...], active: Any
    ) -> _NumericExpansion:
        e = self.emitter
        function, capacity = e.numeric_functions[name]
        before = builder.block
        body = builder.function.append_basic_block("numeric.basis")
        after = builder.function.append_basic_block("numeric.basis.done")
        builder.cbranch(active, body, after)
        builder.position_at_end(body)
        args = [e._pack_bits(builder, term.bits) for term in terms]
        value = builder.call(function, [*args, e.current_api, e.current_context])
        builder.branch(after)
        builder.position_at_end(after)
        result = builder.phi(self.aggregate_type(capacity))
        result.add_incoming(e.ir.Constant(self.aggregate_type(capacity), None), before)
        result.add_incoming(value, body)
        return self.unpack(builder, result, capacity)

    def lower(self, builder: Any, value: SSAValue, values: list[Any]) -> _NumericExpansion | None:
        e = self.emitter
        op, args = opcode(value), operands(value)
        one = _Complex(e._c(e.double, 1.0), e._c(e.double, 0.0))
        if op == "promote":
            if args[0].type == TERM:
                term, factor = values[0], one
            else:
                term = _Term(_Bits(tuple(e._c(e.i64, 0) for _ in range(e.word_count)), e.width))
                factor = self._scalar(builder, values[0])
            return self._compact(builder, ((term, factor),))
        if op == "neg" and args[0].type == TERM:
            return _NumericExpansion(((values[0], _Complex(e._c(e.double, -1.0), one.imag)),))
        expansions = [part for part in values if isinstance(part, _NumericExpansion)]
        if op in {"add", "sub"} and len(expansions) == 2:
            left, right = expansions
            if len(left.terms) + len(right.terms) > self.limit:
                return None
            if op == "sub":
                right = self._scale(builder, right, _Complex(e._c(e.double, -1.0), one.imag))
            return self._add(builder, left, right)
        if op in {"mul", "neg"} and expansions:
            factor = (
                self._scalar(builder, values[0])
                if op == "mul"
                else _Complex(e._c(e.double, -1.0), one.imag)
            )
            return self._scale(builder, expansions[0], factor)
        if op not in {"product", "adjoint"} or len(expansions) != len(values):
            return None
        entry = e.numeric_functions.get(op)
        if entry is None:
            return None
        pairs = len(expansions[0].terms) * (len(expansions[1].terms) if op == "product" else 1)
        if pairs * entry[1] > self.limit:
            return None
        result: list[tuple[_Term, _Complex]] = []
        for term, factor in expansions[0].terms:
            if op == "adjoint":
                source = self._basis_call(builder, op, (term,), self._nonzero(builder, factor))
                conjugate = _Complex(factor.real, builder.fneg(factor.imag))
                result.extend(self._scale(builder, source, conjugate).terms)
            else:
                for right_term, coefficient in expansions[1].terms:
                    active = builder.and_(
                        self._nonzero(builder, factor), self._nonzero(builder, coefficient)
                    )
                    source = self._basis_call(builder, op, (term, right_term), active)
                    result.extend(
                        self._scale(builder, source, self._mul(builder, factor, coefficient)).terms
                    )
        return self._compact(builder, tuple(result))

    def materialize(self, builder: Any, value: _NumericExpansion) -> Any:
        """
        Copy numeric slots once at an arena boundary, with entry-block scratch.
        """
        e = self.emitter
        count = len(value.terms)
        with builder.goto_entry_block():
            keys = builder.alloca(
                e.ir.ArrayType(e.i64, max(1, count * e.word_count)), name="numeric.keys"
            )
            factors = builder.alloca(
                e.ir.ArrayType(e.double, max(1, 2 * count)), name="numeric.factors"
            )
        zero = e._c(e.i32, 0)
        for slot, (term, factor) in enumerate(value.terms):
            for word, bits in enumerate(term.bits.words):
                builder.store(
                    bits, builder.gep(keys, [zero, e._c(e.i32, slot * e.word_count + word)])
                )
            builder.store(factor.real, builder.gep(factors, [zero, e._c(e.i32, 2 * slot)]))
            builder.store(factor.imag, builder.gep(factors, [zero, e._c(e.i32, 2 * slot + 1)]))
        return e._api_call(
            builder,
            21,
            [
                builder.gep(keys, [zero, zero]),
                builder.gep(factors, [zero, zero]),
                e._c(e.i64, count),
            ],
        )
