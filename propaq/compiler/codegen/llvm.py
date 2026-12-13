"""Compile xDSL basis programs and fixed-capacity actions through LLVM."""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

from xdsl.dialects.builtin import ModuleOp
from xdsl.dialects.func import FuncOp
from xdsl.ir import BlockArgument, SSAValue

from propaq.compiler.dialects import (
    BITS,
    BOOL,
    COMPLEX,
    EXPANSION,
    INT,
    REAL,
    bits_per_unit,
    function_name,
    functions,
    literal,
    opcode,
    operands,
    verify_program,
)
from propaq.compiler.passes.analysis import _expand
from propaq.compiler.passes.pipeline import optimize
from propaq.compiler.passes.rotation import Rotation, analyze_rotation

from .jit import jit_compile

if TYPE_CHECKING:
    from propaq.basis import Basis

    from .lowering import CompiledProgram


class LLVMCompileUnsupported(ValueError):
    """The xDSL action is outside the fixed-capacity LLVM subset."""


@dataclass(frozen=True)
class _Bits:
    words: tuple[Any, ...]
    width: Any


@dataclass(frozen=True)
class _Term:
    bits: _Bits


@dataclass(frozen=True)
class _Complex:
    real: Any
    imag: Any


@dataclass(frozen=True)
class CompiledBatch:
    """A retained MCJIT kernel and its ABI metadata."""

    function_address: int
    word_count: int
    max_branches: int
    n_units: int
    module_ir: str
    owner: tuple[Any, ...]
    _basis_bits: int

    @property
    def address(self) -> int:
        """Return the exported C ABI function address."""
        return self.function_address

    def run(
        self,
        keys: Sequence[int | Sequence[int]],
        generator: int | Sequence[int],
        angle: float,
    ) -> tuple[list[list[list[int]]], list[list[list[float]]], list[int]]:
        """Return output keys, complex factor pairs, and counts by input row.

        Keys and the generator are integer masks or sequences of integer words.

        Raises:
            TypeError: If a word is not an integer.
            ValueError: If a key exceeds the compiled width or the angle is not finite.
        """
        angle = float(angle)
        if not isfinite(angle):
            raise ValueError("gate actions require finite numeric angles")
        rows = [
            _normalize_words(row, self.word_count, self.n_units * self._basis_bits) for row in keys
        ]
        gen = _normalize_words(generator, self.word_count, self.n_units * self._basis_bits)
        count = len(rows)
        key_in = (ctypes.c_uint64 * (count * self.word_count))(
            *(word for row in rows for word in row)
        )
        generator_in = (ctypes.c_uint64 * self.word_count)(*gen)
        slots = count * self.max_branches
        key_out = (ctypes.c_uint64 * (slots * self.word_count))()
        factor_out = (ctypes.c_double * (slots * 2))()
        counts_out = (ctypes.c_uint32 * count)()
        function_type = ctypes.CFUNCTYPE(
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
        )
        function = function_type(self.function_address)
        status = function(
            key_in,
            count,
            generator_in,
            angle,
            key_out,
            factor_out,
            counts_out,
        )
        if status:
            raise RuntimeError(f"LLVM batch kernel returned status {status}")
        key_values = list(key_out)
        factor_values = list(factor_out)
        return (
            [
                [
                    key_values[
                        (row * self.max_branches + slot) * self.word_count : (
                            row * self.max_branches + slot + 1
                        )
                        * self.word_count
                    ]
                    for slot in range(self.max_branches)
                ]
                for row in range(count)
            ],
            [
                [
                    factor_values[
                        (row * self.max_branches + slot) * 2 : (row * self.max_branches + slot + 1)
                        * 2
                    ]
                    for slot in range(self.max_branches)
                ]
                for row in range(count)
            ],
            list(counts_out),
        )


def _normalize_words(words: int | Sequence[int], word_count: int, logical_width: int) -> list[int]:
    if hasattr(words, "bits"):
        words = words.bits
    if hasattr(words, "words"):
        words = words.words
    if isinstance(words, int):
        if words < 0 or words >= 1 << logical_width:
            raise ValueError("term integer does not fit its logical width")
        normalized = [words >> (64 * index) & ((1 << 64) - 1) for index in range(word_count)]
    elif hasattr(words, "value") and isinstance(words.value, int):
        if words.value < 0 or words.value >= 1 << logical_width:
            raise ValueError("term bitmask does not fit its logical width")
        normalized = [words.value >> (64 * index) & ((1 << 64) - 1) for index in range(word_count)]
    else:
        normalized = [operator.index(word) for word in words]
    if len(normalized) > word_count or any(word < 0 or word >= 1 << 64 for word in normalized):
        raise ValueError("term words do not fit the compiled LLVM width")
    normalized.extend([0] * (word_count - len(normalized)))
    used_words = max(1, (logical_width + 63) // 64)
    tail = logical_width % 64
    if tail and normalized[logical_width // 64] >> tail:
        raise ValueError("term has nonzero padding bits beyond its logical width")
    if any(normalized[used_words:]):
        raise ValueError("term has nonzero padding words beyond its logical width")
    return normalized


class _Emitter:
    def __init__(self, module, n_units: int, width: int, word_count: int, max_branches: int):
        from llvmlite import binding, ir

        self.ir = ir
        self.module = module
        self.n_units = n_units
        self.width = width
        self.max_branches = max_branches
        self.word_count = word_count
        self.i1 = ir.IntType(1)
        self.i32 = ir.IntType(32)
        self.i64 = ir.IntType(64)
        self.double = ir.DoubleType()
        self.i64_ptr = self.i64.as_pointer()
        self.double_ptr = self.double.as_pointer()
        self.i32_ptr = self.i32.as_pointer()
        self.pext = self.pdep = None
        # Zen 1 and Zen 2 use slow microcoded bit permutations. The existing
        # mask-and-shift implementation avoids that cost on these targets.
        if (
            module.triple.startswith("x86_64")
            and binding.get_host_cpu_features().get("bmi2")
            and binding.get_host_cpu_name() not in {"znver1", "znver2"}
        ):
            signature = ir.FunctionType(self.i64, [self.i64, self.i64])
            self.pext = _get_or_declare(ir, module, "llvm.x86.bmi.pext.64", signature)
            self.pdep = _get_or_declare(ir, module, "llvm.x86.bmi.pdep.64", signature)
        self.popcount = _get_or_declare(
            ir, module, "llvm.ctpop.i64", ir.FunctionType(self.i64, [self.i64])
        )
        self.sin = _get_or_declare(
            ir, module, "llvm.sin.f64", ir.FunctionType(self.double, [self.double])
        )
        self.cos = _get_or_declare(
            ir, module, "llvm.cos.f64", ir.FunctionType(self.double, [self.double])
        )

    def _c(self, typ, value):
        return self.ir.Constant(typ, value)

    def _const_int(self, value):
        if isinstance(value, self.ir.Constant) and isinstance(value.type, self.ir.IntType):
            return int(value.constant)
        return None

    def _const_float(self, value):
        if isinstance(value, self.ir.Constant) and value.type == self.double:
            return float(value.constant)
        return None

    def _mask_tail(self, builder, bits: _Bits) -> _Bits:
        if bits.width == 0:
            return _Bits(tuple(self._c(self.i64, 0) for _ in bits.words), 0)
        tail = bits.width % 64
        words = list(bits.words)
        used_words = max(1, (bits.width + 63) // 64)
        if tail:
            mask = (1 << tail) - 1
            words[bits.width // 64] = builder.and_(words[bits.width // 64], self._c(self.i64, mask))
        for index in range(used_words, self.word_count):
            words[index] = self._c(self.i64, 0)
        return _Bits(tuple(words), bits.width)

    def _as_complex(self, value):
        if isinstance(value, _Complex):
            return value
        if isinstance(value.type, self.ir.DoubleType):
            return _Complex(value, self._c(self.double, 0.0))
        if isinstance(value.type, self.ir.IntType):
            return _Complex(self._to_double(None, value), self._c(self.double, 0.0))
        raise LLVMCompileUnsupported(f"expected scalar coefficient, got {value.type}")

    def _to_double(self, builder, value):
        if value.type == self.double:
            return value
        if isinstance(value.type, self.ir.IntType):
            builder = builder or self._builder
            if value.type == self.i1:
                return builder.uitofp(value, self.double)
            return builder.sitofp(value, self.double)
        raise LLVMCompileUnsupported(f"cannot convert {value.type} to f64")

    def _to_int64(self, builder, value):
        if value.type == self.i64:
            return value
        if value.type == self.i1:
            return builder.zext(value, self.i64)
        raise LLVMCompileUnsupported(f"cannot convert {value.type} to i64")

    def _complex_mul(self, builder, left, right):
        a, b = self._as_complex(left), self._as_complex(right)
        real = builder.fsub(builder.fmul(a.real, b.real), builder.fmul(a.imag, b.imag))
        imag = builder.fadd(builder.fmul(a.real, b.imag), builder.fmul(a.imag, b.real))
        return _Complex(real, imag)

    def _complex_add(self, builder, left, right, subtract=False):
        a, b = self._as_complex(left), self._as_complex(right)
        op = builder.fsub if subtract else builder.fadd
        return _Complex(op(a.real, b.real), op(a.imag, b.imag))

    def _compact_even(self, builder, word):
        if self.pext is not None:
            return builder.call(self.pext, [word, self._c(self.i64, 0x5555555555555555)])
        value = builder.and_(word, self._c(self.i64, 0x5555555555555555))
        for shift, mask in (
            (1, 0x3333333333333333),
            (2, 0x0F0F0F0F0F0F0F0F),
            (4, 0x00FF00FF00FF00FF),
            (8, 0x0000FFFF0000FFFF),
            (16, 0x00000000FFFFFFFF),
        ):
            value = builder.and_(
                builder.or_(value, builder.lshr(value, self._c(self.i64, shift))),
                self._c(self.i64, mask),
            )
        return value

    def _spread_even(self, builder, word):
        if self.pdep is not None:
            return builder.call(self.pdep, [word, self._c(self.i64, 0x5555555555555555)])
        value = builder.and_(word, self._c(self.i64, 0x00000000FFFFFFFF))
        for shift, mask in (
            (16, 0x0000FFFF0000FFFF),
            (8, 0x00FF00FF00FF00FF),
            (4, 0x0F0F0F0F0F0F0F0F),
            (2, 0x3333333333333333),
            (1, 0x5555555555555555),
        ):
            value = builder.and_(
                builder.or_(value, builder.shl(value, self._c(self.i64, shift))),
                self._c(self.i64, mask),
            )
        return value

    def _slice(self, builder, source: _Bits, start: int, stop: int, step: int) -> _Bits:
        if step <= 0:
            raise LLVMCompileUnsupported("bit-mask slice steps must be positive")
        if start < 0:
            start += source.width
        if stop < 0:
            stop += source.width
        start = max(0, min(source.width, start))
        stop = max(0, min(source.width, stop))
        width = max(0, (stop - start + step - 1) // step)
        zeros = [self._c(self.i64, 0) for _ in range(self.word_count)]
        if step == 2 and start in {0, 1} and stop == source.width:
            packed = [zeros[i] for i in range(self.word_count)]
            for source_index, word in enumerate(source.words):
                shifted = builder.lshr(word, self._c(self.i64, start)) if start else word
                compacted = self._compact_even(builder, shifted)
                dest = source_index // 2
                if dest < self.word_count:
                    part = compacted
                    if source_index % 2:
                        part = builder.shl(part, self._c(self.i64, 32))
                    packed[dest] = builder.or_(packed[dest], part)
            return self._mask_tail(builder, _Bits(tuple(packed), width))
        packed = list(zeros)
        for out_index, source_index in enumerate(range(start, stop, step)):
            source_word = source.words[source_index // 64]
            bit = builder.and_(
                builder.lshr(source_word, self._c(self.i64, source_index % 64)),
                self._c(self.i64, 1),
            )
            shifted = builder.shl(bit, self._c(self.i64, out_index % 64))
            dest = out_index // 64
            packed[dest] = builder.or_(packed[dest], shifted)
        return self._mask_tail(builder, _Bits(tuple(packed), width))

    def _prefix_parity(self, builder, source: _Bits) -> _Bits:
        words, carry = [], self._c(self.i64, 0)
        for word in source.words:
            prefix = word
            for shift in (1, 2, 4, 8, 16, 32):
                prefix = builder.xor(prefix, builder.shl(prefix, self._c(self.i64, shift)))
            words.append(builder.xor(builder.shl(prefix, self._c(self.i64, 1)), carry))
            parity = builder.call(self.popcount, [word])
            odd = builder.and_(parity, self._c(self.i64, 1))
            carry = builder.xor(carry, builder.sub(self._c(self.i64, 0), odd))
        return self._mask_tail(builder, _Bits(tuple(words), source.width))

    def _select_stride(self, builder, bits: _Bits, start: int, step: int) -> _Bits:
        """Select fixed bit positions without packing them before a reduction."""
        selected = []
        for index, word in enumerate(bits.words):
            offset = 64 * index
            first = max(start, offset)
            first += (start - first) % step
            mask = sum(1 << (position - offset) for position in range(first, offset + 64, step))
            selected.append(builder.and_(word, self._c(self.i64, mask)))
        return _Bits(tuple(selected), bits.width)

    def _count(self, builder, bits: _Bits):
        result = self._c(self.i64, 0)
        for word in bits.words:
            result = builder.add(result, builder.call(self.popcount, [word]))
        return result

    def _eval(self, value: SSAValue, env: dict[SSAValue, Any], builder):
        self._builder = builder
        if value in env:
            return env[value]
        op = opcode(value)
        args = operands(value)
        if op == "constant":
            value_literal = literal(value)
            if value.type == BOOL:
                return self._c(self.i1, bool(value_literal))
            if value.type == INT:
                return self._c(self.i64, int(value_literal))
            if value.type == REAL:
                return self._c(self.double, float(value_literal))
            if value.type == COMPLEX:
                return _Complex(
                    self._c(self.double, float(value_literal[0])),
                    self._c(self.double, float(value_literal[1])),
                )
            raise LLVMCompileUnsupported("unsupported constant type")
        if isinstance(value, BlockArgument):
            raise LLVMCompileUnsupported("unbound SSA block argument")
        if op == "bits":
            term = self._eval(args[0], env, builder)
            if isinstance(term, _Term):
                return term.bits
            raise LLVMCompileUnsupported("bits expects a term")
        if op == "units":
            return self._c(self.i64, self.n_units)
        if op == "width":
            return self._c(self.i64, self._eval(args[0], env, builder).width)
        if op == "with_bits":
            term = self._eval(args[0], env, builder)
            bits = self._eval(args[1], env, builder)
            return _Term(
                bits
                if bits.width == self.width
                else self._mask_tail(builder, _Bits(bits.words, self.width))
            )
        if op == "mask":
            scalar = self._eval(args[0], env, builder)
            mask_width = self._const_int(self._eval(args[1], env, builder))
            if mask_width is None:
                raise LLVMCompileUnsupported("mask width must be compile-time constant")
            words = [self._c(self.i64, 0) for _ in range(self.word_count)]
            words[0] = scalar if scalar.type == self.i64 else builder.zext(scalar, self.i64)
            return self._mask_tail(builder, _Bits(tuple(words), mask_width))
        if op == "slice":
            source = self._eval(args[0], env, builder)
            fields = [self._const_int(self._eval(arg, env, builder)) for arg in args[1:]]
            if any(field is None for field in fields):
                raise LLVMCompileUnsupported("slice bounds must be compile-time constants")
            return self._slice(builder, source, *fields)
        if op == "interleave":
            left, right = (self._eval(arg, env, builder) for arg in args)
            if left.width != right.width or left.width * 2 > self.width:
                raise LLVMCompileUnsupported("interleave does not fit the compiled mask width")
            out = [self._c(self.i64, 0) for _ in range(self.word_count)]
            for chunk in range((left.width + 31) // 32):
                source_index = chunk // 2
                shift = 32 * (chunk % 2)
                a = builder.and_(
                    builder.lshr(left.words[source_index], self._c(self.i64, shift)),
                    self._c(self.i64, 0xFFFFFFFF),
                )
                b = builder.and_(
                    builder.lshr(right.words[source_index], self._c(self.i64, shift)),
                    self._c(self.i64, 0xFFFFFFFF),
                )
                part = builder.or_(
                    self._spread_even(builder, a),
                    builder.shl(self._spread_even(builder, b), self._c(self.i64, 1)),
                )
                out[chunk] = part
            return self._mask_tail(builder, _Bits(tuple(out), left.width * 2))
        if op == "prefix_parity":
            return self._prefix_parity(builder, self._eval(args[0], env, builder))
        is_mask_any = op == "any" and args and args[0].type == BITS
        if op in {"count", "count_stride", "any_stride", "to_int", "bit"} or is_mask_any:
            bits = self._eval(args[0], env, builder)
            if op in {"count_stride", "any_stride"}:
                start = self._const_int(self._eval(args[1], env, builder))
                step = self._const_int(self._eval(args[2], env, builder))
                if start is None or step is None:
                    raise LLVMCompileUnsupported("mask stride must be compile-time constant")
                if step > 0 and start >= 0:
                    selected = self._select_stride(builder, bits, start, step)
                    if op == "any_stride":
                        return self._any(builder, selected)
                    return self._count(builder, selected)
                bits = self._slice(builder, bits, start, bits.width, step)
            if op in {"count", "count_stride"}:
                return self._count(builder, bits)
            if op in {"any", "any_stride"}:
                return self._any(builder, bits)
            if op == "to_int":
                if bits.width > 63:
                    raise LLVMCompileUnsupported("batch to_int requires at most 63 logical bits")
                return bits.words[0]
            index = self._eval(args[1], env, builder)
            constant_index = self._const_int(index)
            if constant_index is not None:
                if constant_index < 0 or constant_index >= bits.width:
                    return self._c(self.i64, 0)
                selected = bits.words[constant_index // 64]
                shifted = builder.lshr(selected, self._c(self.i64, constant_index % 64))
                return builder.zext(
                    builder.trunc(builder.and_(shifted, self._c(self.i64, 1)), self.i1), self.i64
                )
            selected = self._c(self.i64, 0)
            word_index = builder.udiv(index, self._c(self.i64, 64))
            bit_index = builder.urem(index, self._c(self.i64, 64))
            for word_number, word in enumerate(bits.words):
                cond = builder.icmp_unsigned("==", word_index, self._c(self.i64, word_number))
                selected = builder.select(cond, word, selected)
            result = builder.and_(builder.lshr(selected, bit_index), self._c(self.i64, 1))
            return result
        if op == "call":
            raise LLVMCompileUnsupported("unexpanded call in LLVM expression")
        values = [self._eval(arg, env, builder) for arg in args]
        if op in {"and", "or", "xor"}:
            left, right = values
            if isinstance(left, _Bits):
                if not isinstance(right, _Bits):
                    right = self._scalar_mask(builder, right, left.width)
                methods = {"and": builder.and_, "or": builder.or_, "xor": builder.xor}
                return _Bits(
                    tuple(methods[op](a, b) for a, b in zip(left.words, right.words)),
                    left.width,
                )
            method = {
                "and": builder.and_ if value.type != BOOL else builder.and_,
                "or": builder.or_ if value.type != BOOL else builder.or_,
                "xor": builder.xor,
            }[op]
            return method(left, right)
        if op == "invert":
            source = values[0]
            if isinstance(source, _Bits):
                return self._mask_tail(
                    builder, _Bits(tuple(builder.not_(w) for w in source.words), source.width)
                )
            return builder.not_(source)
        if op in {"shl", "shr"}:
            source, count = values
            if isinstance(source, _Bits):
                fixed_count = self._const_int(count)
                if fixed_count is None:
                    raise LLVMCompileUnsupported("bit-mask shifts require static counts")
                return self._shift(builder, source, fixed_count, op == "shl")
            fixed_count = self._const_int(count)
            if fixed_count is None or not 0 <= fixed_count < 64:
                raise LLVMCompileUnsupported("scalar i64 shifts require a static count in [0, 63]")
            return builder.shl(source, count) if op == "shl" else builder.ashr(source, count)
        if op == "cast":
            source = values[0]
            if value.type == REAL:
                return self._to_double(builder, source)
            if value.type == INT:
                return self._to_int64(builder, source)
            if value.type == COMPLEX:
                return self._as_complex(source)
            return source
        if op == "neg":
            source = values[0]
            if isinstance(source, _Complex):
                return _Complex(builder.fneg(source.real), builder.fneg(source.imag))
            if source.type == self.i1:
                source = self._to_int64(builder, source)
            return builder.fneg(source) if source.type == self.double else builder.neg(source)
        if op in {"real", "imag", "conj"}:
            source = self._as_complex(values[0])
            if op == "real":
                return source.real
            if op == "imag":
                return source.imag
            return _Complex(source.real, builder.fneg(source.imag))
        if op in {"sin", "cos"}:
            source = self._to_double(builder, values[0])
            return builder.call(self.sin if op == "sin" else self.cos, [source])
        if op == "sqrt":
            sqrt_fn = self.module.declare_intrinsic("llvm.sqrt", [self.double])
            return builder.call(sqrt_fn, [self._to_double(builder, values[0])])
        if op in {"add", "sub", "mul", "div"}:
            left, right = values
            if isinstance(left, _Complex) or isinstance(right, _Complex):
                if op == "mul":
                    return self._complex_mul(builder, left, right)
                if op in {"add", "sub"}:
                    return self._complex_add(builder, left, right, subtract=op == "sub")
                raise LLVMCompileUnsupported("complex division is outside the LLVM action subset")
            if value.type == REAL or left.type == self.double or right.type == self.double:
                left, right = self._to_double(builder, left), self._to_double(builder, right)
                return {
                    "add": builder.fadd,
                    "sub": builder.fsub,
                    "mul": builder.fmul,
                    "div": builder.fdiv,
                }[op](left, right)
            left, right = self._to_int64(builder, left), self._to_int64(builder, right)
            return {
                "add": builder.add,
                "sub": builder.sub,
                "mul": builder.mul,
                "div": builder.sdiv,
            }[op](left, right)
        if op in {"floordiv", "mod"}:
            left, right = values
            divisor = self._const_int(right)
            dividend = self._const_int(left)
            if divisor is None or divisor == 0:
                raise LLVMCompileUnsupported("integer division requires a known nonzero divisor")
            if divisor == -1 and dividend is None:
                raise LLVMCompileUnsupported("division by -1 may overflow signed i64")
            if dividend is not None:
                result = dividend // divisor if op == "floordiv" else dividend % divisor
                if not -(1 << 63) <= result < (1 << 63):
                    raise LLVMCompileUnsupported("integer division result does not fit signed i64")
                return self._c(self.i64, result)
            quotient = builder.sdiv(left, right)
            remainder = builder.srem(left, right)
            adjust = builder.and_(
                builder.icmp_signed("!=", remainder, self._c(self.i64, 0)),
                builder.icmp_signed("<", builder.xor(left, right), self._c(self.i64, 0)),
            )
            if op == "floordiv":
                return builder.select(adjust, builder.sub(quotient, self._c(self.i64, 1)), quotient)
            return builder.select(adjust, builder.add(remainder, right), remainder)
        if op == "pow":
            base, exponent = values
            if not isinstance(base, _Complex):
                base = self._as_complex(base)
            return self._complex_pow_i(builder, base, exponent)
        if op in {"eq", "ne"}:
            left, right = values
            if isinstance(left, _Bits):
                equal = self._bits_equal(builder, left, right)
            elif isinstance(left, _Term):
                equal = self._bits_equal(builder, left.bits, right.bits)
            elif isinstance(left, _Complex) or isinstance(right, _Complex):
                a, b = self._as_complex(left), self._as_complex(right)
                equal = builder.and_(
                    builder.fcmp_ordered("==", a.real, b.real),
                    builder.fcmp_ordered("==", a.imag, b.imag),
                )
            elif left.type == self.double or right.type == self.double:
                equal = builder.fcmp_ordered(
                    "==", self._to_double(builder, left), self._to_double(builder, right)
                )
            else:
                left, right = self._to_int64(builder, left), self._to_int64(builder, right)
                equal = builder.icmp_signed("==", left, right)
            return builder.not_(equal) if op == "ne" else equal
        if op in {"lt", "le", "gt", "ge"}:
            left, right = values
            pred = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
            if left.type == self.double or right.type == self.double:
                return builder.fcmp_ordered(
                    pred, self._to_double(builder, left), self._to_double(builder, right)
                )
            return builder.icmp_signed(
                pred, self._to_int64(builder, left), self._to_int64(builder, right)
            )
        if op in {"all", "any"}:
            result = values[0]
            for item in values[1:]:
                result = builder.and_(result, item) if op == "all" else builder.or_(result, item)
            return result
        if op == "not":
            return builder.not_(values[0])
        raise LLVMCompileUnsupported(f"unsupported xDSL operation {op!r}")

    def _scalar_mask(self, builder, scalar, width):
        words = [self._c(self.i64, 0) for _ in range(self.word_count)]
        words[0] = scalar if scalar.type == self.i64 else builder.zext(scalar, self.i64)
        return self._mask_tail(builder, _Bits(tuple(words), width))

    def _any(self, builder, bits: _Bits):
        result = self._c(self.i1, 0)
        for word in bits.words:
            result = builder.or_(result, builder.icmp_unsigned("!=", word, self._c(self.i64, 0)))
        return result

    def _bits_equal(self, builder, left: _Bits, right: _Bits):
        if left.width != right.width:
            return self._c(self.i1, 0)
        result = self._c(self.i1, 1)
        for a, b in zip(left.words, right.words):
            result = builder.and_(result, builder.icmp_unsigned("==", a, b))
        return result

    def _shift(self, builder, bits: _Bits, count: int, left: bool):
        if count < 0:
            raise LLVMCompileUnsupported("negative mask shifts are unsupported")
        if count >= bits.width:
            return _Bits(tuple(self._c(self.i64, 0) for _ in bits.words), bits.width)
        whole, part = divmod(count, 64)
        words = []
        for index in range(self.word_count):
            source_index = index - whole if left else index + whole
            if source_index < 0 or source_index >= self.word_count:
                words.append(self._c(self.i64, 0))
                continue
            value = (
                (
                    builder.shl(bits.words[source_index], self._c(self.i64, part))
                    if left
                    else builder.lshr(bits.words[source_index], self._c(self.i64, part))
                )
                if part
                else bits.words[source_index]
            )
            adjacent = source_index - 1 if left else source_index + 1
            if part and 0 <= adjacent < self.word_count:
                carried = (
                    builder.lshr(bits.words[adjacent], self._c(self.i64, 64 - part))
                    if left
                    else builder.shl(bits.words[adjacent], self._c(self.i64, 64 - part))
                )
                value = builder.or_(value, carried)
            words.append(value)
        return self._mask_tail(builder, _Bits(tuple(words), bits.width))

    def _complex_pow_i(self, builder, base: _Complex, exponent):
        real, imag = self._const_float(base.real), self._const_float(base.imag)
        if (
            real is None
            or imag is None
            or (real, imag) not in {(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)}
        ):
            raise LLVMCompileUnsupported("integer powers require a constant unit complex base")
        period = 2 if imag == 0.0 else 4
        index = builder.and_(exponent, self._c(self.i64, period - 1))
        options = [complex(real, imag) ** power for power in range(period)]
        selected = _Complex(
            self._c(self.double, options[0].real), self._c(self.double, options[0].imag)
        )
        for power, result in enumerate(options[1:], start=1):
            condition = builder.icmp_unsigned("==", index, self._c(self.i64, power))
            selected = _Complex(
                builder.select(condition, self._c(self.double, result.real), selected.real),
                builder.select(condition, self._c(self.double, result.imag), selected.imag),
            )
        return selected

    def _eval_return(self, function: FuncOp, inputs: Sequence[Any], builder):
        args = tuple(function.body.block.args)
        if len(args) != len(inputs):
            raise LLVMCompileUnsupported("LLVM helper has unexpected argument count")
        env: dict[SSAValue, Any] = dict(zip(args, inputs))
        returns = [op for op in function.body.block.ops if op.name == "propaq.return"]
        if len(returns) != 1:
            raise LLVMCompileUnsupported("LLVM helper must have one return")
        return self._eval(returns[0].values[0], env, builder)

    def _flatten_expansion(self, value, env, builder, scale=None):
        self._builder = builder
        args = operands(value)
        scale = scale or _Complex(self._c(self.double, 1.0), self._c(self.double, 0.0))
        op = opcode(value)
        if op == "promote":
            term = self._eval(args[0], env, builder)
            if not isinstance(term, _Term):
                raise LLVMCompileUnsupported("only term promotion is batchable")
            return [(term, scale)]
        if op in {"add", "sub"} and value.type == EXPANSION:
            left = self._flatten_expansion(args[0], env, builder, scale)
            right_scale = scale
            if op == "sub":
                right_scale = _Complex(builder.fneg(scale.real), builder.fneg(scale.imag))
            return left + self._flatten_expansion(args[1], env, builder, right_scale)
        if op == "mul" and value.type == EXPANSION:
            coefficient = self._as_complex(self._eval(args[0], env, builder))
            return self._flatten_expansion(
                args[1], env, builder, self._complex_mul(builder, coefficient, scale)
            )
        raise LLVMCompileUnsupported(f"expansion op {op!r} is not streamable by this kernel")

    def _store_branch(self, builder, row, slot: int, term: _Term, factor: _Complex, outputs):
        keys_out, factors_out = outputs
        slot_index = builder.add(
            builder.mul(row, self._c(self.i64, self.max_branches)), self._c(self.i64, slot)
        )
        for index, word in enumerate(term.bits.words):
            offset = builder.add(
                builder.mul(slot_index, self._c(self.i64, self.word_count)),
                self._c(self.i64, index),
            )
            builder.store(word, builder.gep(keys_out, [offset]))
        factor_index = builder.mul(slot_index, self._c(self.i64, 2))
        builder.store(factor.real, builder.gep(factors_out, [factor_index]))
        builder.store(
            factor.imag,
            builder.gep(factors_out, [builder.add(factor_index, self._c(self.i64, 1))]),
        )

    def _write_count(self, builder, row, count, counts_out):
        builder.store(
            self._c(self.i32, count),
            builder.gep(counts_out, [row]),
        )

    def _build_rotation_row(
        self,
        builder,
        function,
        rotation: Rotation,
        row,
        source,
        generator,
        cosine,
        sine,
        outputs,
        counts_out,
    ):
        source_term, generator_term = _Term(source), _Term(generator)
        guard_fn, sign_fn = rotation.guard, rotation.sign
        guard = self._eval_return(guard_fn, [source_term, generator_term], builder)
        sign = self._eval_return(sign_fn, [source_term, generator_term], builder)
        sign = self._to_double(builder, sign)
        then_block = function.append_basic_block("unchanged")
        else_block = function.append_basic_block("rotated")
        merge_block = function.append_basic_block("row.done")
        builder.cbranch(guard, then_block, else_block)

        builder.position_at_end(then_block)
        unit = _Complex(self._c(self.double, 1.0), self._c(self.double, 0.0))
        self._store_branch(builder, row, 0, source_term, unit, outputs)
        self._write_count(builder, row, 1, counts_out)
        builder.branch(merge_block)

        builder.position_at_end(else_block)
        sine = builder.fmul(sign, sine)
        cos_factor = _Complex(cosine, self._c(self.double, 0.0))
        sin_factor = _Complex(sine, self._c(self.double, 0.0))
        child_words = tuple(
            builder.xor(left, right) for left, right in zip(source.words, generator.words)
        )
        child = _Term(self._mask_tail(builder, _Bits(child_words, self.width)))
        self._store_branch(builder, row, 0, source_term, cos_factor, outputs)
        self._store_branch(builder, row, 1, child, sin_factor, outputs)
        self._write_count(builder, row, 2, counts_out)
        builder.branch(merge_block)
        builder.position_at_end(merge_block)

    def _build_fixed_row(self, builder, row, values, env, outputs, counts_out):
        flattened = self._flatten_expansion(values, env, builder)
        if not 1 <= len(flattened) <= self.max_branches:
            raise LLVMCompileUnsupported("fixed expansion exceeds its output slot capacity")
        for slot, (term, coefficient) in enumerate(flattened):
            self._store_branch(builder, row, slot, term, coefficient, outputs)
        self._write_count(builder, row, len(flattened), counts_out)

    def build(self, action: FuncOp, rotation: Rotation | None, fixed_expression=None):
        ir = self.ir
        function_type = ir.FunctionType(
            self.i32,
            [
                self.i64_ptr,
                self.i64,
                self.i64_ptr,
                self.double,
                self.i64_ptr,
                self.double_ptr,
                self.i32_ptr,
            ],
        )
        function = ir.Function(self.module, function_type, name="propaq_batch")
        keys_in, row_count, generator_in, angle, keys_out, factors_out, counts_out = function.args
        for output in (keys_out, factors_out, counts_out):
            output.attributes.add("noalias")
        entry = function.append_basic_block("entry")
        loop = function.append_basic_block("batch.loop")
        body = function.append_basic_block("batch.body")
        exit_block = function.append_basic_block("batch.exit")
        builder = ir.IRBuilder(entry)
        cosine = builder.call(self.cos, [angle]) if rotation is not None else None
        sine = builder.call(self.sin, [angle]) if rotation is not None else None
        generator_words = []
        for index in range(self.word_count):
            word = builder.load(builder.gep(generator_in, [self._c(self.i64, index)]))
            generator_words.append(word)
        generator_bits = self._mask_tail(builder, _Bits(tuple(generator_words), self.width))
        builder.branch(loop)

        builder.position_at_end(loop)
        row = builder.phi(self.i64, name="row")
        row.add_incoming(self._c(self.i64, 0), entry)
        done = builder.icmp_unsigned(">=", row, row_count)
        builder.cbranch(done, exit_block, body)

        builder.position_at_end(body)
        row_offset = builder.mul(row, self._c(self.i64, self.word_count))
        source_words = []
        for index in range(self.word_count):
            offset = builder.add(row_offset, self._c(self.i64, index))
            word = builder.load(builder.gep(keys_in, [offset]))
            source_words.append(word)
        source_bits = self._mask_tail(builder, _Bits(tuple(source_words), self.width))
        if rotation is not None:
            self._build_rotation_row(
                builder,
                function,
                rotation,
                row,
                source_bits,
                generator_bits,
                cosine,
                sine,
                (keys_out, factors_out),
                counts_out,
            )
        else:
            args = tuple(action.body.block.args)
            env = {args[0]: _Term(source_bits), args[1]: _Term(generator_bits), args[2]: angle}
            self._build_fixed_row(
                builder, row, fixed_expression, env, (keys_out, factors_out), counts_out
            )
        next_row = builder.add(row, self._c(self.i64, 1))
        backedge = builder.block
        builder.branch(loop)
        row.add_incoming(next_row, backedge)

        builder.position_at_end(exit_block)
        builder.ret(self._c(self.i32, 0))
        return function


def width_words(logical_width: int) -> list[int]:
    """Return the minimum number of u64 words for a logical bit width."""
    return [0] * max(1, (logical_width + 63) // 64)


def _get_or_declare(ir, module, name, function_type):
    current = module.globals.get(name)
    if current is not None:
        return current
    return ir.Function(module, function_type, name=name)


def _fixed_action_expression(module, action):
    if any(op.regions for op in action.body.block.ops):
        raise LLVMCompileUnsupported("conditional action is not in the fixed-expression subset")
    returns = [op for op in action.body.block.ops if op.name == "propaq.return"]
    if len(returns) != 1 or returns[0].values[0].type != EXPANSION:
        raise LLVMCompileUnsupported("LLVM batch action must return one fixed expansion")
    definitions = {function_name(fn): fn for fn in functions(module)}
    try:
        return _expand(returns[0].values[0], definitions)
    except (KeyError, ValueError) as exc:
        raise LLVMCompileUnsupported(f"action cannot be statically expanded: {exc}") from exc


def _branch_count(value) -> int:
    op = opcode(value)
    args = operands(value)
    if op == "promote":
        return 1
    if op in {"add", "sub"} and value.type == EXPANSION:
        return _branch_count(args[0]) + _branch_count(args[1])
    if op == "mul" and value.type == EXPANSION:
        return _branch_count(args[1])
    raise LLVMCompileUnsupported(f"expansion op {op!r} has no fixed branch count")


def compile_batch(
    basis: type[Basis], n_units: int, *, algebra: ModuleOp | None = None
) -> CompiledBatch:
    """Compile a basis action for one fixed unit count and bounded branch count.

    Args:
        basis: Basis class to compile.
        n_units: Number of basis units, at least 1.
        algebra: Verified xDSL module of `basis`. The frontend compiles it if this value is
            `None`.

    Returns:
        The retained kernel with its ABI metadata.

    Raises:
        RuntimeError: If llvmlite is missing or LLVM does not export the kernel.
        ValueError: If `n_units` is not a positive integer.
        LLVMCompileUnsupported: If the action is outside the fixed-capacity subset.
    """
    try:
        from llvmlite import binding, ir
    except ImportError as exc:
        raise RuntimeError("LLVM batch compilation requires llvmlite") from exc

    if isinstance(n_units, bool) or not isinstance(n_units, int) or n_units < 1:
        raise ValueError("n_units must be a positive integer")
    if algebra is None:
        from propaq.compiler.frontend import compile_basis

        algebra = compile_basis(basis)
    module = optimize(algebra.clone())
    verify_program(module)
    unit_bits = bits_per_unit(module)
    logical_width = n_units * unit_bits
    required_words = max(1, (logical_width + 63) // 64)
    word_count = 1 << (required_words - 1).bit_length()
    if word_count > 64:
        raise LLVMCompileUnsupported("LLVM supports at most 64 u64 words per term")
    action = next(fn for fn in functions(module) if function_name(fn) == "conjugate")
    rotation = analyze_rotation(module)
    fixed_expression = None
    if rotation is not None:
        max_branches = 2
    else:
        fixed_expression = _fixed_action_expression(module, action)
        if len(action.body.block.args) != 3:
            raise LLVMCompileUnsupported("LLVM actions must accept source, generator, and angle")
        max_branches = _branch_count(fixed_expression)
        if not 1 <= max_branches <= 4:
            raise LLVMCompileUnsupported("LLVM fixed actions support one to four output branches")
    llvm_module = ir.Module(name=f"propaq.{basis.__name__}.{n_units}")
    llvm_module.triple = binding.get_default_triple()
    emitter = _Emitter(llvm_module, n_units, logical_width, word_count, max_branches)
    emitter.build(action, rotation, fixed_expression)
    jit = jit_compile(str(llvm_module))
    address = jit.engine.get_function_address("propaq_batch")
    if not address:
        raise RuntimeError("LLVM did not export the batch kernel")
    return CompiledBatch(
        address,
        word_count,
        max_branches,
        n_units,
        str(jit.module_ref),
        (jit.engine, jit.module_ref, jit.target_machine),
        unit_bits,
    )


def compile_program(
    basis: type[Basis],
    n_units: int,
    symbols: Sequence[str] = (),
    clifford_frame: bool | None = None,
    *,
    algebra: ModuleOp | None = None,
) -> CompiledProgram:
    """Compile a typed xDSL basis to native action and query entry points.

    This function forwards its arguments to `lower_program`. See that function for the
    meaning of each argument and for the raised exceptions.
    """
    from .lowering import lower_program

    return lower_program(basis, n_units, symbols, clifford_frame, algebra=algebra)
