"""
Lower verified Propaq SSA functions and runtime entry points to LLVM.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import SSAValue

from propaq.compiler.basis_kind import basis_kind
from propaq.compiler.dialects import (
    BITS,
    BOOL,
    COMPLEX,
    EXPANSION,
    INT,
    REAL,
    TERM,
    bits_per_unit,
    clifford_frame,
    function_args,
    function_name,
    functions,
    literal,
    module_name,
    opcode,
    operands,
    result_type,
    stable_digest,
    verify_program,
)
from propaq.compiler.frontend import BasisCompileError
from propaq.compiler.passes.analysis import unchanged_fold
from propaq.compiler.passes.pipeline import optimize
from propaq.compiler.passes.rotation import analyze_rotation
from propaq.compiler.passes.storage import positions_per_weight
from propaq.compiler.passes.symbolic import validate_symbolic

from .abi import RUNTIME_ABI_TAG, RUNTIME_ABI_VERSION, RUNTIME_API_FIELDS
from .bitmask import DynamicBitMasks
from .jit import jit_compile
from .llvm import (
    CompiledBatch,
    LLVMCompileUnsupported,
    _Bits,
    _Complex,
    _Emitter,
    _Term,
    compile_batch,
)
from .numeric import _NumericExpansion, _NumericExpansionLowerer

if TYPE_CHECKING:
    from propaq.basis import Basis

_HAS_ACTION = 1 << 0
_HAS_PHASE = 1 << 1
_HAS_SYMBOLIC = 1 << 2
_HAS_NOISE = 1 << 3
_HAS_KEEP = 1 << 4
_HAS_NOISE_KEY = 1 << 5
_SUPPORTS_FRAME = 1 << 6
_HAS_PRODUCT = 1 << 7
_HAS_ADJOINT = 1 << 8
_HAS_BINARY_ROTATION = 1 << 9


@dataclass(frozen=True)
class CompiledProgram:
    """
    Retained LLVM program and the native ABI metadata needed to call it.
    """

    action_address: int
    symbolic_action_address: int | None
    queries: dict[str, int]
    function_addresses: dict[str, int]
    fold_address: int | None
    word_count: int
    n_units: int
    bits_per_unit: int
    state_bits_per_unit: int
    basis_name: str
    file_identity: str
    kind: str
    flags: int
    source_hash: str
    fingerprint: str
    max_positions_per_weight: int | None
    module_ir: str
    symbols: tuple[str, ...]
    fixed_action: CompiledBatch | None
    owner: tuple[Any, ...]
    rotation_sign_address: int | None = None

    @property
    def addresses(self) -> dict[str, int]:
        """
        Return the flat address map expected by the native descriptor.
        """
        result = dict(self.queries)
        result["action"] = self.action_address
        if self.symbolic_action_address is not None:
            result["symbolic_action"] = self.symbolic_action_address
        if self.fixed_action is not None:
            result["fixed_action"] = self.fixed_action.function_address
        if self.fold_address is not None:
            result["fold"] = self.fold_address
        if self.rotation_sign_address is not None:
            result["rotation_sign"] = self.rotation_sign_address
        return result

    @property
    def max_fixed_branches(self) -> int:
        """
        Return the fixed action's output capacity, or zero if unavailable.
        """
        return self.fixed_action.max_branches if self.fixed_action is not None else 0


def _constant_unit_phase(value: SSAValue) -> complex | None:
    """
    Return a constant phase in the set 1, -1, i and -i.
    """
    op = opcode(value)
    if op == "neg":
        parent = _constant_unit_phase(operands(value)[0])
        return None if parent is None else -parent
    if op != "constant" or value.type not in {BOOL, INT, REAL, COMPLEX}:
        return None
    raw = literal(value)
    number = complex(*raw) if value.type == COMPLEX else complex(raw)
    return number if number in {1, -1, 1j, -1j} else None


def _identifier(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def _llvm_api_type(ir):
    """
    Build the frozen native RuntimeApi vtable type.
    """
    i32, i64, f64 = ir.IntType(32), ir.IntType(64), ir.DoubleType()
    voidp, i64p = ir.IntType(8).as_pointer(), i64.as_pointer()
    api = ir.global_context.get_identified_type("propaq.RuntimeApi")
    api_ptr = api.as_pointer()
    product_cb = ir.FunctionType(i64, [i64p, i64p, api_ptr, voidp]).as_pointer()
    adjoint_cb = ir.FunctionType(i64, [i64p, api_ptr, voidp]).as_pointer()
    signatures = [
        ir.FunctionType(i64, [voidp, f64, f64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(f64, [voidp, i64, i32]),
        ir.FunctionType(i64, [voidp]),
        ir.FunctionType(i64, [voidp, i64p, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64, i64, product_cb]),
        ir.FunctionType(i64, [voidp, i64, adjoint_cb]),
        ir.FunctionType(i32, [voidp, i64, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(i64, [voidp, i64]),
        ir.FunctionType(ir.VoidType(), [voidp, i32]),
        ir.FunctionType(i64, [voidp, i64p, f64.as_pointer(), i64]),
    ]
    if len(signatures) != len(RUNTIME_API_FIELDS):
        raise RuntimeError("compiler RuntimeApi layout does not match its ABI metadata")
    if api.is_opaque:
        api.set_body(*([signature.as_pointer() for signature in signatures]))
    return api, api_ptr, product_cb, adjoint_cb, signatures


def _llvm_type(ir, attr, symbolic: bool, bits_type, complex_type):
    if attr == BOOL:
        return ir.IntType(1)
    if attr == INT:
        return ir.IntType(64)
    if attr in {REAL, COMPLEX}:
        if symbolic:
            return ir.IntType(64)
        return ir.DoubleType() if attr == REAL else complex_type
    if attr in {BITS, TERM}:
        return bits_type
    if attr == EXPANSION:
        return ir.IntType(64)
    raise LLVMCompileUnsupported(f"unsupported xDSL function type {attr}")


class _ProgramEmitter(DynamicBitMasks, _Emitter):
    """
    Lower operation SSA while delegating dynamic algebra to RuntimeApi.
    """

    state_width: int

    def __init__(
        self,
        *args,
        api_type,
        mode,
        function_map,
        callbacks,
        numeric_functions=None,
        numeric_limit=0,
        numeric_capacity=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.api_type = api_type
        self.mode = mode
        self.function_map = function_map
        self.callbacks = callbacks
        self.symbolic = mode == "symbolic"
        self.bits_type = self.ir.LiteralStructType(
            [self.ir.ArrayType(self.i64, self.word_count), self.i64]
        )
        self.complex_type = self.ir.LiteralStructType([self.double, self.double])
        self.current_api = None
        self.current_context = None
        self.numeric_functions = numeric_functions if numeric_functions is not None else {}
        self.numeric_capacity = numeric_capacity
        self.numeric = (
            _NumericExpansionLowerer(self, numeric_limit)
            if not self.symbolic and numeric_limit > 0
            else None
        )

    def _api_call(self, builder, index, args):
        if self.numeric is not None:
            materialized = {}
            converted = []
            for argument in args:
                if isinstance(argument, _NumericExpansion):
                    identity = id(argument)
                    if identity not in materialized:
                        materialized[identity] = self.numeric.materialize(builder, argument)
                    argument = materialized[identity]
                converted.append(argument)
            args = converted
        field_ptr = builder.gep(
            self.current_api,
            [self._c(self.i32, 0), self._c(self.i32, index)],
            inbounds=True,
        )
        callee = builder.load(field_ptr)
        return builder.call(callee, [self.current_context, *args])

    def _pack_bits(self, builder, bits: _Bits):
        array_type = self.ir.ArrayType(self.i64, self.word_count)
        array = self.ir.Constant(array_type, self.ir.Undefined)
        for index, word in enumerate(bits.words):
            array = builder.insert_value(array, word, index)
        result = self.ir.Constant(self.bits_type, self.ir.Undefined)
        result = builder.insert_value(result, array, 0)
        return builder.insert_value(result, self._width_value(bits.width), 1)

    def _unpack_bits(self, builder, value, width_hint=None):
        array = builder.extract_value(value, 0)
        width = builder.extract_value(value, 1)
        words = tuple(builder.extract_value(array, index) for index in range(self.word_count))
        constant_width = self._const_int(width)
        if constant_width is None:
            constant_width = width if width_hint is None else width_hint
        return _Bits(words, constant_width)

    def _pack_complex(self, builder, value):
        result = self.ir.Constant(self.complex_type, self.ir.Undefined)
        result = builder.insert_value(result, value.real, 0)
        return builder.insert_value(result, value.imag, 1)

    def _type(self, attr):
        if attr == EXPANSION and self.numeric_capacity is not None:
            return self.numeric.aggregate_type(self.numeric_capacity)
        return _llvm_type(self.ir, attr, self.symbolic, self.bits_type, self.complex_type)

    def _constant_scalar(self, builder, real, imag=0.0):
        return self._api_call(
            builder,
            0,
            [self._c(self.double, float(real)), self._c(self.double, float(imag))],
        )

    def _scalar_id(self, builder, value, source_type=None):
        if self.symbolic and source_type in {REAL, COMPLEX}:
            return value
        if isinstance(value, _Complex):
            real = self._to_double(builder, value.real)
            imag = self._to_double(builder, value.imag)
            return self._api_call(builder, 0, [real, imag])
        if value.type == self.double:
            return self._api_call(builder, 0, [value, self._c(self.double, 0.0)])
        if isinstance(value.type, self.ir.IntType):
            if source_type == BOOL:
                value = builder.zext(value, self.i64)
            number = self._to_double(builder, value)
            return self._api_call(builder, 0, [number, self._c(self.double, 0.0)])
        raise LLVMCompileUnsupported(f"cannot convert {value.type} to a scalar handle")

    def _callback_ptr(self, opname):
        return self.callbacks.get((self.mode, opname))

    def _call_function(self, builder, name, args):
        function = self.function_map[(self.mode, name)]
        return builder.call(function, [*args, self.current_api, self.current_context])

    def _eval(self, value: SSAValue, env: dict[SSAValue, Any], builder):
        self._builder = builder
        if value in env:
            return env[value]
        op = opcode(value)
        args = operands(value)
        if op == "width":
            bits = self._eval(args[0], env, builder)
            return self._width_value(bits.width)
        if op == "mask":
            scalar = self._eval(args[0], env, builder)
            width = self._eval(args[1], env, builder)
            constant_width = self._const_int(width)
            if constant_width is not None:
                width = constant_width
            if scalar.type == self.i1:
                scalar = builder.zext(scalar, self.i64)
            words = [self._c(self.i64, 0) for _ in range(self.word_count)]
            words[0] = scalar
            return self._mask_tail(builder, _Bits(tuple(words), width))
        if op == "with_bits":
            term = self._eval(args[0], env, builder)
            bits = self._eval(args[1], env, builder)
            self._compatible_widths(builder, term.bits.width, bits.width)
            return _Term(self._mask_tail(builder, _Bits(bits.words, term.bits.width)))
        if op == "to_int":
            bits = self._eval(args[0], env, builder)
            invalid = builder.icmp_signed("<", bits.words[0], self._c(self.i64, 0))
            for word in bits.words[1:]:
                invalid = builder.or_(
                    invalid, builder.icmp_unsigned("!=", word, self._c(self.i64, 0))
                )
            self._fail_when(builder, invalid, 9)
            return bits.words[0]
        if op == "slice":
            source = self._eval(args[0], env, builder)
            start, stop, step = (self._eval(arg, env, builder) for arg in args[1:])
            fields = [self._const_int(value) for value in (start, stop, step)]
            if all(field is not None for field in fields):
                start, stop, step = fields
            return self._slice(builder, source, start, stop, step)
        if op == "interleave":
            left, right = (self._eval(arg, env, builder) for arg in args)
            return self._interleave(builder, left, right)
        if op in {"shl", "shr"} and args[0].type == BITS:
            source = self._eval(args[0], env, builder)
            count = self._eval(args[1], env, builder)
            static_count = self._const_int(count)
            return self._shift(
                builder,
                source,
                static_count if static_count is not None and static_count >= 0 else count,
                op == "shl",
            )
        if op in {"shl", "shr"} and args[0].type == INT:
            source = self._eval(args[0], env, builder)
            count = self._eval(args[1], env, builder)
            invalid = builder.or_(
                builder.icmp_signed("<", count, self._c(self.i64, 0)),
                builder.icmp_unsigned(">=", count, self._c(self.i64, 64)),
            )
            self._fail_when(builder, invalid, 4)
            safe_count = builder.select(invalid, self._c(self.i64, 0), count)
            return (
                builder.shl(source, safe_count) if op == "shl" else builder.ashr(source, safe_count)
            )
        if op in {"floordiv", "mod"}:
            left = self._eval(args[0], env, builder)
            right = self._eval(args[1], env, builder)
            zero = builder.icmp_signed("==", right, self._c(self.i64, 0))
            overflow = builder.and_(
                builder.icmp_signed("==", left, self._c(self.i64, -(1 << 63))),
                builder.icmp_signed("==", right, self._c(self.i64, -1)),
            )
            invalid = builder.or_(zero, overflow)
            self._fail_when(builder, invalid, 7)
            safe_left = builder.select(overflow, self._c(self.i64, 0), left)
            safe_right = builder.select(invalid, self._c(self.i64, 1), right)
            quotient = builder.sdiv(safe_left, safe_right)
            remainder = builder.srem(safe_left, safe_right)
            adjust = builder.and_(
                builder.icmp_signed("!=", remainder, self._c(self.i64, 0)),
                builder.icmp_signed("<", builder.xor(safe_left, safe_right), self._c(self.i64, 0)),
            )
            if op == "floordiv":
                return builder.select(adjust, builder.sub(quotient, self._c(self.i64, 1)), quotient)
            return builder.select(adjust, builder.add(remainder, safe_right), remainder)
        if op in {"count_stride", "any_stride"}:
            bits = self._eval(args[0], env, builder)
            start = self._eval(args[1], env, builder)
            step = self._eval(args[2], env, builder)
            static_start, static_step = self._const_int(start), self._const_int(step)
            if (
                static_step is not None
                and static_step > 0
                and static_start is not None
                and static_start >= 0
            ):
                selected = self._select_stride(builder, bits, static_start, static_step)
                return (
                    self._any(builder, selected)
                    if op == "any_stride"
                    else self._count(builder, selected)
                )
            sliced = self._slice(builder, bits, start, bits.width, step)
            return (
                self._any(builder, sliced) if op == "any_stride" else self._count(builder, sliced)
            )
        if op == "bit":
            bits = self._eval(args[0], env, builder)
            index = self._eval(args[1], env, builder)
            invalid = builder.or_(
                builder.icmp_signed("<", index, self._c(self.i64, 0)),
                builder.icmp_unsigned(">=", index, self._width_value(bits.width)),
            )
            self._fail_when(builder, invalid, 6)
            index = builder.select(invalid, self._c(self.i64, 0), index)
            word_index = builder.lshr(index, self._c(self.i64, 6))
            bit_index = builder.and_(index, self._c(self.i64, 63))
            selected = self._select_word(builder, bits.words, word_index)
            return builder.and_(builder.lshr(selected, bit_index), self._c(self.i64, 1))
        if op in {"and", "or", "xor"} and value.type == BITS:
            left = self._eval(args[0], env, builder)
            right = self._eval(args[1], env, builder)
            if isinstance(right, _Bits):
                self._compatible_widths(builder, left.width, right.width)
            else:
                right = self._scalar_mask(builder, right, left.width)
            operation = {"and": builder.and_, "or": builder.or_, "xor": builder.xor}[op]
            return self._mask_tail(
                builder,
                _Bits(
                    tuple(operation(a, b) for a, b in zip(left.words, right.words, strict=True)),
                    left.width,
                ),
            )
        if op == "constant" and self.symbolic and value.type in {REAL, COMPLEX}:
            literal_value = literal(value)
            if value.type == COMPLEX:
                real, imag = literal_value
            else:
                real, imag = literal_value, 0.0
            result = self._api_call(
                builder, 0, [self._c(self.double, float(real)), self._c(self.double, float(imag))]
            )
            env[value] = result
            return result
        if op == "call":
            name = literal(value)
            values = [self._eval(arg, env, builder) for arg in args]
            if self.numeric is not None and value.type == EXPANSION:
                numeric = self.numeric.call(builder, name, values, args)
                if numeric is not None:
                    env[value] = numeric
                    return numeric
            llvm_args = [self._to_llvm(builder, arg, result) for arg, result in zip(args, values)]
            result = self._call_function(builder, name, llvm_args)
            env[value] = self._from_llvm(builder, value.type, result)
            return env[value]
        if op in {"promote", "product", "adjoint"} or (
            op in {"add", "sub", "mul", "neg"} and value.type == EXPANSION
        ):
            result = self._eval_expansion(value, env, builder)
            env[value] = result
            return result
        if self.symbolic and (
            value.type in {REAL, COMPLEX}
            or value.type == BOOL
            and any(arg.type in {REAL, COMPLEX} for arg in args)
        ):
            result = self._eval_symbolic_scalar(value, env, builder)
            env[value] = result
            return result
        if op == "cast":
            source = self._eval(args[0], env, builder)
            if value.type == COMPLEX:
                result = self._as_complex(source)
            elif value.type == REAL:
                result = (
                    source.real
                    if isinstance(source, _Complex)
                    else self._to_double(builder, source)
                )
            elif value.type == INT:
                if isinstance(source, _Complex):
                    source = source.real
                if source.type == self.double:
                    low = self._c(self.double, -(1 << 63))
                    high = self._c(self.double, 1 << 63)
                    invalid = builder.or_(
                        builder.or_(
                            builder.fcmp_ordered("<", source, low),
                            builder.fcmp_ordered(">=", source, high),
                        ),
                        builder.not_(builder.fcmp_ordered("==", source, source)),
                    )
                    self._fail_when(builder, invalid, 9)
                    safe = builder.select(invalid, self._c(self.double, 0.0), source)
                    result = builder.fptosi(safe, self.i64)
                elif source.type == self.i1:
                    result = builder.zext(source, self.i64)
                else:
                    result = source
            elif value.type == BOOL:
                if isinstance(source, _Complex):
                    real_nonzero = builder.fcmp_ordered(
                        "!=", source.real, self._c(self.double, 0.0)
                    )
                    imag_nonzero = builder.fcmp_ordered(
                        "!=", source.imag, self._c(self.double, 0.0)
                    )
                    result = builder.or_(real_nonzero, imag_nonzero)
                else:
                    result = (
                        builder.fcmp_ordered("!=", source, self._c(self.double, 0.0))
                        if source.type == self.double
                        else builder.icmp_signed("!=", source, self._c(source.type, 0))
                    )
            else:
                raise LLVMCompileUnsupported("unsupported scalar cast")
            env[value] = result
            return result
        if op == "pow" and not self.symbolic:
            base = self._eval(args[0], env, builder)
            exponent = self._eval(args[1], env, builder)
            phase = _constant_unit_phase(args[0])
            if phase is None:
                result = self._pow_complex(builder, base, exponent)
            else:
                constant = _Complex(
                    self._c(self.double, phase.real), self._c(self.double, phase.imag)
                )
                result = self._complex_pow_i(builder, constant, exponent)
            env[value] = result
            return result
        if op == "div" and not self.symbolic and value.type == COMPLEX:
            left, right = (self._as_complex(self._eval(arg, env, builder)) for arg in args)
            denominator = builder.fadd(
                builder.fmul(right.real, right.real), builder.fmul(right.imag, right.imag)
            )
            self._fail_when(
                builder,
                builder.fcmp_ordered("==", denominator, self._c(self.double, 0.0)),
                8,
            )
            real = builder.fdiv(
                builder.fadd(
                    builder.fmul(left.real, right.real),
                    builder.fmul(left.imag, right.imag),
                ),
                denominator,
            )
            imag = builder.fdiv(
                builder.fsub(
                    builder.fmul(left.imag, right.real),
                    builder.fmul(left.real, right.imag),
                ),
                denominator,
            )
            result = _Complex(real, imag)
            env[value] = result
            return result
        if op == "div" and not self.symbolic and value.type == REAL:
            right = self._eval(args[1], env, builder)
            denominator = self._to_double(builder, right)
            self._fail_when(
                builder,
                builder.fcmp_ordered("==", denominator, self._c(self.double, 0.0)),
                8,
            )
        result = super()._eval(value, env, builder)
        env[value] = result
        return result

    def _bits_equal(self, builder, left, right):
        self._compatible_widths(builder, left.width, right.width)
        result = self._c(self.i1, 1)
        for a, b in zip(left.words, right.words, strict=True):
            result = builder.and_(result, builder.icmp_unsigned("==", a, b))
        return result

    def _to_llvm(self, builder, value, result):
        if value.type == EXPANSION and isinstance(result, _NumericExpansion):
            if self.numeric_capacity is not None:
                return self.numeric.pack(builder, result, self.numeric_capacity)
            return self.numeric.materialize(builder, result)
        if value.type in {TERM, BITS}:
            return self._pack_bits(builder, result.bits if isinstance(result, _Term) else result)
        if value.type == COMPLEX and not self.symbolic:
            return self._pack_complex(builder, result)
        return result

    def _from_llvm(self, builder, attr, value, width_hint=None):
        if attr == EXPANSION and self.numeric_capacity is not None:
            return self.numeric.unpack(builder, value, self.numeric_capacity)
        if attr == TERM:
            return _Term(self._unpack_bits(builder, value, self.width))
        if attr == BITS:
            return self._unpack_bits(builder, value, width_hint)
        if attr == COMPLEX and not self.symbolic:
            return _Complex(builder.extract_value(value, 0), builder.extract_value(value, 1))
        return value

    def _eval_expansion(self, value, env, builder):
        op, args = opcode(value), operands(value)
        values = [self._eval(arg, env, builder) for arg in args]
        if self.numeric is not None:
            numeric = self.numeric.lower(builder, value, values)
            if numeric is not None:
                return numeric
        if op == "promote":
            operand = args[0]
            pointer = builder.alloca(self.ir.ArrayType(self.i64, self.word_count))
            if operand.type == TERM:
                packed = self._pack_bits(builder, values[0].bits)
                words = builder.extract_value(packed, 0)
                for index in range(self.word_count):
                    word = builder.extract_value(words, index)
                    builder.store(
                        word,
                        builder.gep(pointer, [self._c(self.i32, 0), self._c(self.i32, index)]),
                    )
                scalar = self._constant_scalar(builder, 1.0)
            else:
                for index in range(self.word_count):
                    builder.store(
                        self._c(self.i64, 0),
                        builder.gep(pointer, [self._c(self.i32, 0), self._c(self.i32, index)]),
                    )
                scalar = self._scalar_id(builder, values[0], operand.type)
            return self._api_call(
                builder,
                12,
                [builder.gep(pointer, [self._c(self.i32, 0), self._c(self.i32, 0)]), scalar],
            )
        if op in {"add", "sub"}:
            left, right = values
            if op == "sub":
                neg_one = self._constant_scalar(builder, -1.0)
                right = self._api_call(builder, 14, [right, neg_one])
            return self._api_call(builder, 13, [left, right])
        if op == "mul":
            coefficient, expansion = values
            scalar = self._scalar_id(builder, coefficient, args[0].type)
            return self._api_call(builder, 14, [expansion, scalar])
        if op == "neg":
            source = values[0]
            if args[0].type == TERM:
                packed = self._pack_bits(builder, source.bits)
                words_ptr = builder.alloca(self.ir.ArrayType(self.i64, self.word_count))
                words = builder.extract_value(packed, 0)
                for index in range(self.word_count):
                    word = builder.extract_value(words, index)
                    builder.store(
                        word,
                        builder.gep(
                            words_ptr,
                            [self._c(self.i32, 0), self._c(self.i32, index)],
                        ),
                    )
                unit = self._constant_scalar(builder, 1.0)
                source = self._api_call(
                    builder,
                    12,
                    [
                        builder.gep(words_ptr, [self._c(self.i32, 0), self._c(self.i32, 0)]),
                        unit,
                    ],
                )
            neg_one = self._constant_scalar(builder, -1.0)
            return self._api_call(builder, 14, [source, neg_one])
        if op == "product":
            callback = self._callback_ptr("product")
            if callback is None:
                raise LLVMCompileUnsupported("basis product callback was not generated")
            return self._api_call(builder, 15, [values[0], values[1], callback])
        if op == "adjoint":
            callback = self._callback_ptr("adjoint")
            if callback is None:
                raise LLVMCompileUnsupported("basis adjoint callback was not generated")
            return self._api_call(builder, 16, [values[0], callback])
        raise LLVMCompileUnsupported(f"unsupported expansion operation {op!r}")

    def _eval_symbolic_scalar(self, value, env, builder):
        op, args = opcode(value), operands(value)
        values = [self._eval(arg, env, builder) for arg in args]
        if op == "cast":
            if args[0].type in {REAL, COMPLEX}:
                return values[0]
            if args[0].type == BOOL:
                number = builder.zext(values[0], self.i64)
            else:
                number = values[0]
            real = self._to_double(builder, number)
            return self._api_call(builder, 0, [real, self._c(self.double, 0.0)])
        if op in {"real", "imag"}:
            return self._api_call(builder, 18 if op == "real" else 19, [values[0]])
        if op == "conj":
            return self._api_call(builder, 5, [values[0]])
        if op in {"sin", "cos", "sqrt"}:
            return self._api_call(builder, {"sin": 6, "cos": 7, "sqrt": 8}[op], [values[0]])
        if op == "neg":
            neg_one = self._constant_scalar(builder, -1.0)
            return self._api_call(builder, 3, [values[0], neg_one])
        if op in {"add", "sub", "mul", "div"}:
            if op == "sub":
                minus_one = self._constant_scalar(builder, -1.0)
                left = self._scalar_id(builder, values[0], args[0].type)
                right = self._scalar_id(builder, values[1], args[1].type)
                right = self._api_call(builder, 3, [right, minus_one])
                return self._api_call(builder, 2, [left, right])
            scalars = [
                self._scalar_id(builder, current, arg.type)
                for arg, current in zip(args, values, strict=True)
            ]
            return self._api_call(builder, {"add": 2, "mul": 3, "div": 4}[op], scalars)
        if op == "pow":
            exponent = values[1]
            if args[0].type not in {REAL, COMPLEX}:
                base = self._scalar_id(builder, values[0], args[0].type)
            else:
                base = values[0]
            return self._api_call(builder, 9, [base, exponent])
        if op in {"eq", "ne", "lt", "le", "gt", "ge"}:
            lhs, rhs = [
                self._scalar_id(builder, current, arg.type)
                for arg, current in zip(args, values, strict=True)
            ]
            left_real = self._api_call(builder, 10, [lhs, self._c(self.i32, 0)])
            right_real = self._api_call(builder, 10, [rhs, self._c(self.i32, 0)])
            if op in {"eq", "ne"} and args[0].type == COMPLEX:
                left_imag = self._api_call(builder, 10, [lhs, self._c(self.i32, 1)])
                right_imag = self._api_call(builder, 10, [rhs, self._c(self.i32, 1)])
                real_eq = builder.fcmp_ordered("==", left_real, right_real)
                imag_eq = builder.fcmp_ordered("==", left_imag, right_imag)
                equal = builder.and_(real_eq, imag_eq)
            else:
                pred = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
                return builder.fcmp_ordered(pred, left_real, right_real)
            return builder.not_(equal) if op == "ne" else equal
        raise LLVMCompileUnsupported(f"unsupported symbolic scalar operation {op!r}")

    def _pow_complex(self, builder, base, exponent):
        base = self._as_complex(base)
        function = builder.function
        preheader = builder.block
        header = function.append_basic_block("pow.header")
        body = function.append_basic_block("pow.body")
        after = function.append_basic_block("pow.exit")
        negative = builder.icmp_signed("<", exponent, self._c(self.i64, 0))
        magnitude = builder.select(negative, builder.sub(self._c(self.i64, 0), exponent), exponent)
        one = _Complex(self._c(self.double, 1.0), self._c(self.double, 0.0))
        builder.branch(header)
        builder.position_at_end(header)
        power = builder.phi(self.i64, name="pow.exp")
        real = builder.phi(self.double, name="pow.real")
        imag = builder.phi(self.double, name="pow.imag")
        base_real = builder.phi(self.double, name="pow.base.real")
        base_imag = builder.phi(self.double, name="pow.base.imag")
        power.add_incoming(magnitude, preheader)
        real.add_incoming(one.real, preheader)
        imag.add_incoming(one.imag, preheader)
        base_real.add_incoming(base.real, preheader)
        base_imag.add_incoming(base.imag, preheader)
        more = builder.icmp_unsigned(">", power, self._c(self.i64, 0))
        builder.cbranch(more, body, after)
        builder.position_at_end(body)
        current = _Complex(real, imag)
        current_base = _Complex(base_real, base_imag)
        multiplied = self._complex_mul(builder, current, current_base)
        odd = builder.icmp_unsigned(
            "!=", builder.and_(power, self._c(self.i64, 1)), self._c(self.i64, 0)
        )
        next_real = builder.select(odd, multiplied.real, real)
        next_imag = builder.select(odd, multiplied.imag, imag)
        squared = self._complex_mul(builder, current_base, current_base)
        next_power = builder.lshr(power, self._c(self.i64, 1))
        backedge = builder.block
        builder.branch(header)
        power.add_incoming(next_power, backedge)
        real.add_incoming(next_real, backedge)
        imag.add_incoming(next_imag, backedge)
        base_real.add_incoming(squared.real, backedge)
        base_imag.add_incoming(squared.imag, backedge)
        builder.position_at_end(after)
        denominator = builder.fadd(builder.fmul(real, real), builder.fmul(imag, imag))
        inverse = _Complex(
            builder.fdiv(real, denominator),
            builder.fdiv(builder.fneg(imag), denominator),
        )
        self._fail_when(
            builder,
            builder.and_(
                negative,
                builder.fcmp_ordered("==", denominator, self._c(self.double, 0.0)),
            ),
            8,
        )
        return _Complex(
            builder.select(negative, inverse.real, real),
            builder.select(negative, inverse.imag, imag),
        )


class _FunctionLowerer:
    """
    Emit one verified xDSL function, including structured regions.
    """

    def __init__(self, emitter: _ProgramEmitter, function, llvm_function, mode):
        self.emitter = emitter
        self.function = function
        self.llvm_function = llvm_function
        self.mode = mode
        self.builder = emitter.ir.IRBuilder(llvm_function.append_basic_block("entry"))
        arguments = function_args(function)
        self.api = llvm_function.args[len(arguments)]
        self.context = llvm_function.args[len(arguments) + 1]
        emitter.current_api = self.api
        emitter.current_context = self.context
        self.env = {}
        for index, argument in enumerate(arguments):
            width_hint = (
                emitter.state_width
                if argument.type == BITS and function_name(function) == "overlap" and index == 1
                else None
            )
            self.env[argument] = emitter._from_llvm(
                self.builder, argument.type, llvm_function.args[index], width_hint
            )

    def run(self) -> None:
        """
        Lower the whole function body.

        Raises:
            LLVMCompileUnsupported: If the body does not end in a lowered terminator.
        """
        state, _, _ = self.block(self.function.body.block, self.env)
        if state == "open":
            raise LLVMCompileUnsupported(
                f"function {function_name(self.function)!r} has no lowered terminator"
            )

    def block(self, block: Any, inherited: dict[Any, Any]) -> tuple[str, tuple[Any, ...], Any]:
        """
        Lower the operations of one block.

        Returns:
            The terminator state, the yielded values, and the value environment of the block.
        """
        env = dict(inherited)
        for operation in block.ops:
            name = operation.name
            if name == "propaq.return":
                value = operation.values[0]
                result = self.emitter._eval(value, env, self.builder)
                self.builder.ret(self.emitter._to_llvm(self.builder, value, result))
                return "return", (), env
            elif name == "propaq.if":
                state, values = self.if_op(operation, env)
                if state != "open":
                    return state, values, env
            elif name == "propaq.loop":
                state, values = self.loop_op(operation, env)
                if state != "open":
                    return state, values, env
            elif name == "propaq.yield":
                values = tuple(
                    self.emitter._eval(value, env, self.builder) for value in operation.values
                )
                return "yield", values, env
            elif name == "propaq.unreachable":
                self.builder.unreachable()
                return "unreachable", (), env
            elif name == "propaq.emit":
                raise LLVMCompileUnsupported("emit terminators belong to the action batch wrapper")
            elif name.startswith("propaq.") and operation.results:
                result = self.emitter._eval(operation.results[0], env, self.builder)
                env[operation.results[0]] = result
            else:
                raise LLVMCompileUnsupported(f"unsupported operation {name!r}")
        return "open", (), env

    def if_op(self, operation: Any, env: dict[Any, Any]) -> tuple[str, tuple[Any, ...]]:
        """
        Lower a structured conditional and return its state and merged values.
        """
        condition = self.emitter._eval(operation.condition[0], env, self.builder)
        parent_function = self.llvm_function
        then_block = parent_function.append_basic_block("if.then")
        else_block = parent_function.append_basic_block("if.else")
        merge_block = parent_function.append_basic_block("if.merge")
        self.builder.cbranch(condition, then_block, else_block)
        branches = []
        for source_region, target_block in (
            (operation.then_region, then_block),
            (operation.else_region, else_block),
        ):
            self.builder.position_at_end(target_block)
            state, values, branch_env = self.block(source_region.block, env)
            if state in {"yield", "open"}:
                lowered_values = tuple(
                    self.emitter._to_llvm(self.builder, result, value)
                    for result, value in zip(operation.results, values, strict=True)
                )
                predecessor = self.builder.block
                self.builder.branch(merge_block)
                branches.append((predecessor, lowered_values, branch_env))
            else:
                branches.append((None, (), branch_env))
        self.builder.position_at_end(merge_block)
        if not branches[0][0] and not branches[1][0]:
            return "open", ()
        phis = []
        for index, result in enumerate(operation.results):
            phi = self.builder.phi(self.emitter._type(result.type), name=f"if{index}")
            for predecessor, values, _ in branches:
                if predecessor is not None:
                    phi.add_incoming(values[index], predecessor)
            phis.append(phi)
        results = [
            self.emitter._from_llvm(self.builder, result.type, phi)
            for result, phi in zip(operation.results, phis, strict=True)
        ]
        env.update(zip(operation.results, results))
        return "open", tuple(results)

    def loop_op(self, operation: Any, env: dict[Any, Any]) -> tuple[str, tuple[Any, ...]]:
        """
        Lower a structured loop and return its state and carried values.
        """
        e, b = self.emitter, self.builder
        operands = tuple(operation.operands)
        n_bounds = operation.n_bounds.value.data
        bounds = [e._eval(value, env, b) for value in operands[:n_bounds]]
        initial = [e._eval(value, env, b) for value in operands[n_bounds:]]
        kind = operation.kind.data
        function = self.llvm_function
        preheader = b.block
        initial_values = [
            e._to_llvm(b, result, value)
            for result, value in zip(operation.results, initial, strict=True)
        ]
        initial_induction = bounds[0] if kind == "range" else e._pack_bits(b, bounds[0])
        header = function.append_basic_block("loop.header")
        body = function.append_basic_block("loop.body")
        after = function.append_basic_block("loop.exit")
        b.branch(header)
        b.position_at_end(header)
        if kind == "range":
            induction_phi = b.phi(e.i64, name="loop.i")
            induction_phi.add_incoming(initial_induction, preheader)
        else:
            induction_phi = b.phi(e.bits_type, name="loop.subset")
            induction_phi.add_incoming(initial_induction, preheader)
        carry_phis = [
            b.phi(e._type(result.type), name=f"loop.carry{i}")
            for i, result in enumerate(operation.results)
        ]
        for phi, value in zip(carry_phis, initial_values, strict=True):
            phi.add_incoming(value, preheader)
        if kind == "range":
            condition = b.icmp_signed("<", induction_phi, bounds[1])
            b.cbranch(condition, body, after)
        else:
            b.branch(body)

        b.position_at_end(body)
        block_args = operation.body.block.args
        loop_env = dict(env)
        loop_env[block_args[0]] = (
            induction_phi if kind == "range" else e._unpack_bits(b, induction_phi)
        )
        for argument, phi, result in zip(block_args[1:], carry_phis, operation.results):
            loop_env[argument] = e._from_llvm(b, result.type, phi)
        state, yielded, _ = self.block(operation.body.block, loop_env)
        if state == "yield":
            lowered_yielded = [
                e._to_llvm(b, result, value)
                for result, value in zip(operation.results, yielded, strict=True)
            ]
            latch = b.block
            if kind == "range":
                next_induction = b.add(induction_phi, e._c(e.i64, 1))
                backedge = b.block
                b.branch(header)
                induction_phi.add_incoming(next_induction, backedge)
                for phi, value in zip(carry_phis, lowered_yielded, strict=True):
                    phi.add_incoming(value, backedge)
            else:
                subset = loop_env[block_args[0]]
                is_empty = b.not_(e._any(b, subset))
                latch_block = self.llvm_function.append_basic_block("loop.subset.next")
                b.cbranch(is_empty, after, latch_block)
                b.position_at_end(latch_block)
                next_subset = self._decrement_subset(subset, bounds[0])
                next_induction = e._pack_bits(b, next_subset)
                backedge = b.block
                b.branch(header)
                induction_phi.add_incoming(next_induction, backedge)
                for phi, value in zip(carry_phis, lowered_yielded, strict=True):
                    phi.add_incoming(value, backedge)
            b.position_at_end(after)
            if kind == "range":
                exit_phis = [
                    self._loop_exit_phi(after, header, phi, result)
                    for phi, result in zip(carry_phis, operation.results)
                ]
            else:
                exit_phis = []
                for index, (value, result) in enumerate(
                    zip(lowered_yielded, operation.results, strict=True)
                ):
                    exit_phi = b.phi(e._type(result.type), name=f"subset.exit{index}")
                    exit_phi.add_incoming(value, latch)
                    exit_phis.append(exit_phi)
            exit_values = [
                e._from_llvm(b, result.type, phi)
                for result, phi in zip(operation.results, exit_phis, strict=True)
            ]
            env.update(zip(operation.results, exit_values))
            return "open", tuple(exit_values)

        if kind == "range":
            b.position_at_end(after)
            exit_phis = [
                self._loop_exit_phi(after, header, phi, result)
                for phi, result in zip(carry_phis, operation.results)
            ]
            exit_values = [
                e._from_llvm(b, result.type, phi)
                for result, phi in zip(operation.results, exit_phis, strict=True)
            ]
            env.update(zip(operation.results, exit_values))
            return "open", tuple(exit_values)
        b.position_at_end(after)
        b.unreachable()
        return "return", ()

    def _loop_exit_phi(self, after, predecessor, value, result):
        phi = self.builder.phi(self.emitter._type(result.type), name="loop.exit")
        phi.add_incoming(value, predecessor)
        return phi

    def _decrement_subset(self, subset: _Bits, bound: _Bits):
        e, b = self.emitter, self.builder
        borrow = self._c(e.i1, 1)
        words = []
        for current, limit in zip(subset.words, bound.words):
            decrement = b.zext(borrow, e.i64)
            next_word = b.sub(current, decrement)
            borrow = b.icmp_unsigned("<", current, decrement)
            words.append(b.and_(next_word, limit))
        return e._mask_tail(b, _Bits(tuple(words), subset.width))

    @staticmethod
    def _c(typ, value):
        from llvmlite import ir

        return ir.Constant(typ, value)


class _LLVMProgramLowerer:
    """
    Build all native helpers, batch entry points, and query kernels.
    """

    def __init__(
        self,
        algebra: ModuleOp,
        basis,
        n_units: int,
        symbols=(),
        clifford_frame=None,
        *,
        numeric_expansion_limit: int | None = None,
    ):
        from llvmlite import binding, ir

        self.binding, self.ir = binding, ir
        self.source_hash = stable_digest(algebra)
        self.raw_algebra = algebra.clone()
        self.algebra = optimize(self.raw_algebra)
        self.basis = basis
        self.frame_override = clifford_frame
        verify_program(self.algebra)
        self.functions = {function_name(fn): fn for fn in functions(self.algebra)}
        self.n_units = n_units
        self.bits_per_unit = bits_per_unit(self.algebra)
        self.logical_width = self.n_units * self.bits_per_unit
        self.required_words = max(1, (self.logical_width + 63) // 64)
        self.word_count = 1 << (self.required_words - 1).bit_length()
        if self.word_count > 64:
            raise LLVMCompileUnsupported("LLVM kernels support at most 64 u64 words per term")
        self.state_bits_per_unit = self._state_bits_per_unit()
        self.state_width = self.n_units * self.state_bits_per_unit
        self.symbols = tuple(str(symbol) for symbol in symbols)
        self.module = ir.Module(name=f"propaq.{module_name(self.algebra)}.{n_units}")
        self.module.triple = binding.get_default_triple()
        (
            self.api_type,
            self.api_ptr,
            self.product_callback_type,
            self.adjoint_callback_type,
            self.api_signatures,
        ) = _llvm_api_type(ir)
        self.wordptr = ir.IntType(64).as_pointer()
        self.fixed_action = self._fixed_action()
        # Explicit limits are diagnostic overrides. Automatic selection keeps
        # an existing direct numeric action on its previous lowering.
        selected_limit = numeric_expansion_limit
        if selected_limit is None:
            selected_limit = 8 if self.fixed_action is None else 0
        self.numeric_expansion_limit = min(selected_limit, 64 // self.word_count)
        self.voidptr = ir.IntType(8).as_pointer()
        self.bits_type = ir.LiteralStructType(
            [ir.ArrayType(ir.IntType(64), self.word_count), ir.IntType(64)]
        )
        self.complex_type = ir.LiteralStructType([ir.DoubleType(), ir.DoubleType()])
        self.function_map: dict[tuple[str, str], Any] = {}
        self.callbacks: dict[tuple[str, str], Any] = {}
        self.emitters: dict[str, _ProgramEmitter] = {}
        self.llvm_functions: dict[str, Any] = {}
        self.numeric_functions: dict[str, tuple[Any, int]] = {}
        self.numeric_emitters: dict[str, _ProgramEmitter] = {}
        self._declare_helpers()
        self._declare_callbacks()
        self._lower_helpers()
        self.action_addresses = {
            mode: self._action_wrapper(mode)
            for mode in ("numeric", "symbolic")
            if mode == "numeric" or self._symbolic_allowed
        }
        self.queries = self._query_wrappers()
        self.fold_address = self._fold_wrapper()
        self.rotation_sign = self._rotation_sign_wrapper()
        self._compile_engine()

    def _state_bits_per_unit(self):
        state_fn = self.functions.get("__state_bits_per_unit")
        if state_fn is None:
            return 1
        from propaq.compiler.dialects import literal, opcode, operands

        block = state_fn.body.block
        returns = [op for op in block.ops if op.name == "propaq.return"]
        if len(returns) != 1:
            raise LLVMCompileUnsupported("state width helper must have one return")
        expression = returns[0].values[0]
        if opcode(expression) == "constant":
            return int(literal(expression))
        if opcode(expression) == "mul":
            left, right = operands(expression)
            for candidate in (left, right):
                if opcode(candidate) == "constant":
                    return int(literal(candidate))
        raise LLVMCompileUnsupported("state bits per unit must be compile-time constant")

    def _declare_helpers(self):
        self._symbolic_allowed = False
        try:
            validate_symbolic(self.algebra)
            self._symbolic_allowed = True
        except BasisCompileError:
            pass
        self._modes = ["numeric"] + (["symbolic"] if self._symbolic_allowed else [])
        for mode in self._modes:
            emitter = _ProgramEmitter(
                self.module,
                self.n_units,
                self.logical_width,
                self.word_count,
                4,
                api_type=self.api_type,
                mode=mode,
                function_map=self.function_map,
                callbacks=self.callbacks,
                numeric_functions=self.numeric_functions,
                numeric_limit=self.numeric_expansion_limit,
            )
            emitter.state_width = self.state_width
            self.emitters[mode] = emitter
        for mode in self._modes:
            emitter = self.emitters[mode]
            for name, function in self.functions.items():
                arguments = [emitter._type(arg.type) for arg in function_args(function)]
                arguments.extend([self.api_ptr, self.voidptr])
                return_type = emitter._type(result_type(function))
                llvm_name = f"propaq_{mode}_{_identifier(name)}"
                llvm_fn = self.ir.Function(
                    self.module,
                    self.ir.FunctionType(return_type, arguments),
                    name=llvm_name,
                )
                llvm_fn.attributes.add("alwaysinline")
                self.function_map[(mode, name)] = llvm_fn
                self.llvm_functions[llvm_name] = llvm_fn

        numeric_uses = set()
        for function in self.functions.values():
            for operation in function.walk():
                if operation.name in {"propaq.product", "propaq.adjoint"}:
                    numeric_uses.add(operation.name.split(".", 1)[1])
                elif operation.name == "propaq.call" and operation.results[0].type == EXPANSION:
                    numeric_uses.add(literal(operation.results[0]))
        for name, function in self.functions.items():
            if name not in numeric_uses:
                continue
            capacity = _NumericExpansionLowerer.capacity(function, self.numeric_expansion_limit)
            if capacity is None:
                continue
            emitter = _ProgramEmitter(
                self.module,
                self.n_units,
                self.logical_width,
                self.word_count,
                4,
                api_type=self.api_type,
                mode="numeric",
                function_map=self.function_map,
                callbacks=self.callbacks,
                numeric_functions=self.numeric_functions,
                numeric_limit=self.numeric_expansion_limit,
                numeric_capacity=capacity,
            )
            emitter.state_width = self.state_width
            arguments = [emitter._type(arg.type) for arg in function_args(function)]
            arguments.extend([self.api_ptr, self.voidptr])
            llvm_name = f"propaq_numeric_value_{_identifier(name)}"
            llvm_fn = self.ir.Function(
                self.module,
                self.ir.FunctionType(emitter._type(EXPANSION), arguments),
                name=llvm_name,
            )
            llvm_fn.attributes.add("alwaysinline")
            self.numeric_functions[name] = llvm_fn, capacity
            self.numeric_emitters[name] = emitter
            self.llvm_functions[llvm_name] = llvm_fn

    def _declare_callbacks(self):
        for mode in self._modes:
            for name, callback_type in (
                ("product", self.product_callback_type),
                ("adjoint", self.adjoint_callback_type),
            ):
                if name not in self.functions:
                    continue
                callback_name = f"propaq_{mode}_{name}_callback"
                callback = self.ir.Function(self.module, callback_type.pointee, name=callback_name)
                self.callbacks[(mode, name)] = callback
                self.llvm_functions[callback_name] = callback

    def _lower_helpers(self):
        for mode in self._modes:
            emitter = self.emitters[mode]
            emitter.function_map = self.function_map
            emitter.callbacks = self.callbacks
            for name, function in self.functions.items():
                llvm_function = self.function_map[(mode, name)]
                _FunctionLowerer(emitter, function, llvm_function, mode).run()
            self._lower_callbacks(mode)
        for name, emitter in self.numeric_emitters.items():
            function, _capacity = self.numeric_functions[name]
            _FunctionLowerer(emitter, self.functions[name], function, "numeric").run()

    def _load_term(self, builder, pointer, row=None, width=None):
        words = []
        for index in range(self.word_count):
            offset = self.ir.Constant(self.ir.IntType(64), index)
            if row is not None:
                offset = builder.add(
                    builder.mul(row, self.ir.Constant(self.ir.IntType(64), self.word_count)),
                    offset,
                )
            words.append(builder.load(builder.gep(pointer, [offset], inbounds=True)))
        return _Term(_Bits(tuple(words), self.logical_width if width is None else width))

    def _lower_callbacks(self, mode):
        emitter = self.emitters[mode]
        for name in ("product", "adjoint"):
            callback = self.callbacks.get((mode, name))
            if callback is None:
                continue
            builder = self.ir.IRBuilder(callback.append_basic_block("entry"))
            if name == "product":
                left_ptr, right_ptr, api, context = callback.args
                left = self._load_term(builder, left_ptr)
                right = self._load_term(builder, right_ptr)
                call_args = [
                    emitter._pack_bits(builder, left.bits),
                    emitter._pack_bits(builder, right.bits),
                    api,
                    context,
                ]
            else:
                key_ptr, api, context = callback.args
                term = self._load_term(builder, key_ptr)
                call_args = [emitter._pack_bits(builder, term.bits), api, context]
            helper = self.function_map[(mode, name)]
            builder.ret(builder.call(helper, call_args))

    def _action_wrapper(self, mode):
        ir = self.ir
        i32, i64, f64 = ir.IntType(32), ir.IntType(64), ir.DoubleType()
        fn_type = ir.FunctionType(
            i32,
            [
                self.wordptr,
                i64,
                self.wordptr,
                i64,
                f64,
                f64,
                i32,
                self.api_ptr,
                self.voidptr,
            ],
        )
        fn = ir.Function(self.module, fn_type, name=f"propaq_{mode}_batch_action")
        keys, rows, generator_ptr, angle_id, phase_re, phase_im, kind, api, context = fn.args
        emitter = self.emitters[mode]
        emitter.current_api, emitter.current_context = api, context
        entry = fn.append_basic_block("entry")
        header = fn.append_basic_block("batch.header")
        body = fn.append_basic_block("batch.body")
        latch = fn.append_basic_block("batch.latch")
        after = fn.append_basic_block("batch.exit")
        builder = ir.IRBuilder(entry)
        generator = self._load_term(builder, generator_ptr)
        numeric_angle = None
        if mode == "numeric":
            load_angle = fn.append_basic_block("angle.load")
            angle_ready = fn.append_basic_block("angle.ready")
            needs_angle = builder.and_(
                builder.icmp_unsigned("<", kind, ir.Constant(i32, 2)),
                builder.icmp_unsigned("!=", rows, ir.Constant(i64, 0)),
            )
            builder.cbranch(needs_angle, load_angle, angle_ready)
            builder.position_at_end(load_angle)
            value = emitter._api_call(builder, 10, [angle_id, ir.Constant(i32, 0)])
            builder.branch(angle_ready)
            builder.position_at_end(angle_ready)
            numeric_angle = builder.phi(f64, name="angle")
            numeric_angle.add_incoming(ir.Constant(f64, 0.0), entry)
            numeric_angle.add_incoming(value, load_angle)
        preheader = builder.block
        builder.branch(header)
        builder.position_at_end(header)
        row = builder.phi(i64, name="row")
        row.add_incoming(ir.Constant(i64, 0), preheader)
        more = builder.icmp_unsigned("<", row, rows)
        builder.cbranch(more, body, after)
        builder.position_at_end(body)
        source = self._load_term(builder, keys, row)
        dispatch = [fn.append_basic_block(f"kind.{i}") for i in range(4)]
        invalid = fn.append_basic_block("kind.invalid")
        for index in range(3):
            next_check = fn.append_basic_block(f"kind.check.{index + 1}")
            is_kind = builder.icmp_unsigned("==", kind, ir.Constant(i32, index))
            builder.cbranch(is_kind, dispatch[index], next_check)
            builder.position_at_end(next_check)
        last = builder.icmp_unsigned("==", kind, ir.Constant(i32, 3))
        builder.cbranch(last, dispatch[3], invalid)
        builder.position_at_end(invalid)
        builder.ret(ir.Constant(i32, -2))

        dispatch_specs = (
            ("conjugate", [source, generator, None], True),
            ("noise", [source, None], True),
            ("product", [source, generator], False),
            ("adjoint", [source], False),
        )
        for index, (helper_name, values, takes_angle) in enumerate(dispatch_specs):
            builder.position_at_end(dispatch[index])
            helper = self.function_map.get((mode, helper_name))
            if helper is None:
                builder.ret(ir.Constant(i32, -2))
                continue
            source_fn = self.functions[helper_name]
            source_args = function_args(source_fn)
            helper_values = list(values)
            if takes_angle:
                angle = angle_id if mode == "symbolic" else numeric_angle
                helper_values[2 if helper_name == "conjugate" else 1] = angle
            if helper_name == "conjugate" and len(source_args) == 4:
                phase = (
                    emitter._api_call(builder, 0, [phase_re, phase_im])
                    if mode == "symbolic"
                    else _Complex(phase_re, phase_im)
                )
                helper_values.append(phase)
            call_values = [
                emitter._to_llvm(builder, argument, value)
                for argument, value in zip(source_args, helper_values, strict=True)
            ]
            result = builder.call(helper, [*call_values, api, context])
            is_error = builder.icmp_unsigned("==", result, ir.Constant(i64, (1 << 64) - 1))
            error_block = fn.append_basic_block(f"kind.{index}.error")
            emit_block = fn.append_basic_block(f"kind.{index}.emit")
            builder.cbranch(is_error, error_block, emit_block)
            builder.position_at_end(error_block)
            builder.ret(ir.Constant(i32, -1))
            builder.position_at_end(emit_block)
            status = emitter._api_call(builder, 17, [row, result])
            is_ok = builder.icmp_signed("==", status, ir.Constant(i32, 0))
            ok_block = fn.append_basic_block(f"kind.{index}.next")
            error_status = fn.append_basic_block(f"kind.{index}.status")
            builder.cbranch(is_ok, ok_block, error_status)
            builder.position_at_end(error_status)
            builder.ret(status)
            builder.position_at_end(ok_block)
            builder.branch(latch)
        builder.position_at_end(latch)
        next_value = builder.add(row, ir.Constant(i64, 1))
        builder.branch(header)
        row.add_incoming(next_value, latch)
        builder.position_at_end(after)
        builder.ret(ir.Constant(i32, 0))
        return fn

    def _batch_header(self, fn, keys, rows, builder):
        i64 = self.ir.IntType(64)
        header = fn.append_basic_block("batch.header")
        body = fn.append_basic_block("batch.body")
        latch = fn.append_basic_block("batch.latch")
        after = fn.append_basic_block("batch.exit")
        preheader = builder.block
        builder.branch(header)
        builder.position_at_end(header)
        row = builder.phi(i64, name="row")
        row.add_incoming(self.ir.Constant(i64, 0), preheader)
        condition = builder.icmp_unsigned("<", row, rows)
        builder.cbranch(condition, body, after)
        return row, body, latch, after, header

    def _query_wrappers(self):
        result = {}
        for name in ("weight", "keep", "noise_key", "overlap"):
            if name not in self.functions:
                continue
            result[name] = self._query_wrapper(name)
        result["canonical"] = self._canonical_wrapper()
        return result

    def _query_wrapper(self, name):
        ir = self.ir
        i32, i64, f64 = ir.IntType(32), ir.IntType(64), ir.DoubleType()
        output_type = (
            i32.as_pointer()
            if name == "weight"
            else f64.as_pointer()
            if name == "overlap"
            else i64.as_pointer()
        )
        arguments = [self.wordptr, i64, i64]
        if name == "overlap":
            arguments.extend([self.wordptr, i64])
        arguments.extend([self.api_ptr, self.voidptr, output_type])
        fn = ir.Function(self.module, ir.FunctionType(i32, arguments), name=f"propaq_query_{name}")
        keys, rows, units = fn.args[:3]
        keys.attributes.add("captures(none)")
        fn.args[-1].attributes.add("noalias")
        if name == "overlap":
            state_ptr, state_words = fn.args[3:5]
            api, context, output = fn.args[5:8]
        else:
            state_ptr = state_words = None
            api, context, output = fn.args[3:6]
        if units.attributes is not None:
            units.attributes.add("noundef")
        emitter = self.emitters["numeric"]
        emitter.current_api, emitter.current_context = api, context
        builder = ir.IRBuilder(fn.append_basic_block("entry"))
        wrong_size = builder.icmp_unsigned("!=", units, ir.Constant(i64, self.n_units))
        invalid = fn.append_basic_block("invalid.units")
        preheader = fn.append_basic_block("units.ok")
        builder.cbranch(wrong_size, invalid, preheader)
        builder.position_at_end(invalid)
        builder.ret(ir.Constant(i32, -2))
        builder.position_at_end(preheader)
        row, body, latch, after, header = self._batch_header(fn, keys, rows, builder)
        builder.position_at_end(body)
        term = self._load_term(builder, keys, row)
        arguments = [term]
        source_args = function_args(self.functions[name])
        if name == "overlap":
            state_values = []
            for index in range(self.word_count):
                in_range = builder.icmp_unsigned("<", ir.Constant(i64, index), state_words)
                load_block = fn.append_basic_block(f"state.load.{index}")
                zero_block = fn.append_basic_block(f"state.zero.{index}")
                merge_block = fn.append_basic_block(f"state.merge.{index}")
                builder.cbranch(in_range, load_block, zero_block)
                builder.position_at_end(load_block)
                loaded = builder.load(builder.gep(state_ptr, [ir.Constant(i64, index)]))
                builder.branch(merge_block)
                load_pred = builder.block
                builder.position_at_end(zero_block)
                builder.branch(merge_block)
                zero_pred = builder.block
                builder.position_at_end(merge_block)
                merged = builder.phi(i64, name=f"state.word{index}")
                merged.add_incoming(loaded, load_pred)
                merged.add_incoming(ir.Constant(i64, 0), zero_pred)
                state_values.append(merged)
            state_mask = _Bits(tuple(state_values), self.state_width)
            arguments.append(state_mask)
        llvm_args = [
            emitter._to_llvm(builder, arg, value)
            for arg, value in zip(source_args, arguments, strict=True)
        ]
        helper = self.function_map[("numeric", name)]
        value = builder.call(helper, [*llvm_args, api, context])
        if name == "weight":
            invalid_weight = builder.or_(
                builder.icmp_signed("<", value, ir.Constant(i64, 0)),
                builder.icmp_unsigned(">", value, ir.Constant(i64, (1 << 32) - 1)),
            )
            emitter._fail_when(builder, invalid_weight, 9)
            stored = builder.trunc(value, i32)
            builder.store(stored, builder.gep(output, [row]))
        elif name == "overlap":
            if result_type(self.functions[name]) == COMPLEX:
                real, imag = builder.extract_value(value, 0), builder.extract_value(value, 1)
            else:
                real, imag = value, ir.Constant(f64, 0.0)
            offset = builder.mul(row, ir.Constant(i64, 2))
            builder.store(real, builder.gep(output, [offset]))
            builder.store(imag, builder.gep(output, [builder.add(offset, ir.Constant(i64, 1))]))
        else:
            if result_type(self.functions[name]) == BOOL:
                value = builder.zext(value, i64)
            builder.store(value, builder.gep(output, [row]))
        builder.branch(latch)
        builder.position_at_end(latch)
        next_row = builder.add(row, ir.Constant(i64, 1))
        builder.branch(header)
        row.add_incoming(next_row, latch)
        builder.position_at_end(after)
        builder.ret(ir.Constant(i32, 0))
        return fn

    def _canonical_wrapper(self):
        ir = self.ir
        i32, i64 = ir.IntType(32), ir.IntType(64)
        fn = ir.Function(
            self.module,
            ir.FunctionType(
                i32,
                [self.wordptr, i64, i64, self.api_ptr, self.voidptr, self.wordptr],
            ),
            name="propaq_query_canonical",
        )
        keys, rows, units, _api, _context, output = fn.args
        builder = ir.IRBuilder(fn.append_basic_block("entry"))
        bad = builder.icmp_unsigned("!=", units, ir.Constant(i64, self.n_units))
        invalid = fn.append_basic_block("invalid.units")
        preheader = fn.append_basic_block("units.ok")
        builder.cbranch(bad, invalid, preheader)
        builder.position_at_end(invalid)
        builder.ret(ir.Constant(i32, -2))
        builder.position_at_end(preheader)
        row, body, latch, after, header = self._batch_header(fn, keys, rows, builder)
        builder.position_at_end(body)
        term = self._load_term(builder, keys, row)
        canonical = self.emitters["numeric"]._mask_tail(builder, term.bits)
        offset = builder.mul(row, ir.Constant(i64, self.word_count))
        for index, word in enumerate(canonical.words):
            current = builder.add(offset, ir.Constant(i64, index))
            builder.store(word, builder.gep(output, [current]))
        builder.branch(latch)
        builder.position_at_end(latch)
        next_row = builder.add(row, ir.Constant(i64, 1))
        builder.branch(header)
        row.add_incoming(next_row, latch)
        builder.position_at_end(after)
        builder.ret(ir.Constant(i32, 0))
        return fn

    def _fold_wrapper(self):
        from xdsl.ir import Block

        from propaq.compiler.dialects import (
            emit_value,
            make_function,
            make_return,
            make_value,
        )
        from propaq.compiler.passes.analysis import _expand
        from propaq.compiler.passes.fold import linear_mask

        predicate = unchanged_fold(self.algebra)
        if predicate is None:
            return None
        action = self.functions["conjugate"]
        action_args = function_args(action)
        guard_block = Block(arg_types=[arg.type for arg in action_args])
        angle_zero = make_value("constant", REAL, value=0.0)
        bindings = {
            action_args[0]: guard_block.args[0],
            action_args[1]: guard_block.args[1],
            action_args[2]: angle_zero,
        }
        if len(action_args) == 4:
            bindings[action_args[3]] = make_value("constant", COMPLEX, value=(1.0, 0.0))
        guard_value = emit_value(guard_block, _expand(predicate, self.functions, bindings))
        guard_block.add_op(make_return([guard_value]))
        guard_fn = make_function(
            "__propaq_fold_guard",
            [arg.name_hint for arg in action_args],
            [arg.type for arg in action_args],
            BOOL,
            guard_block,
        )
        try:
            mask_fn = linear_mask(self.algebra, predicate)
        except (ValueError, KeyError):
            mask_fn = None
        self._add_generated_function(guard_fn)
        if mask_fn is not None:
            self._add_generated_function(mask_fn)
        emitter = self.emitters["numeric"]
        emitter.function_map = self.function_map
        generator_ptr_type = self.wordptr
        wrapper = self.ir.Function(
            self.module,
            self.ir.FunctionType(
                self.ir.IntType(32),
                [generator_ptr_type, self.api_ptr, self.voidptr, generator_ptr_type],
            ),
            name="propaq_fold_mask",
        )
        generator_ptr, api, context, output_ptr = wrapper.args
        emitter.current_api, emitter.current_context = api, context
        builder = self.ir.IRBuilder(wrapper.append_basic_block("entry"))
        generator = self._load_term(builder, generator_ptr)
        zero_source_value = _Term(
            _Bits(
                tuple(self.ir.Constant(self.ir.IntType(64), 0) for _ in range(self.word_count)),
                self.logical_width,
            )
        )
        common_args = [zero_source_value, generator, self.ir.Constant(self.ir.DoubleType(), 0.0)]
        if len(action_args) == 4:
            common_args.append(
                _Complex(
                    self.ir.Constant(self.ir.DoubleType(), 1.0),
                    self.ir.Constant(self.ir.DoubleType(), 0.0),
                )
            )
        guard_llvm = self.function_map[("numeric", "__propaq_fold_guard")]
        guard_values = [
            emitter._to_llvm(builder, arg, value)
            for arg, value in zip(action_args, common_args, strict=True)
        ]
        guard_result = builder.call(
            guard_llvm,
            [*guard_values, emitter.current_api, emitter.current_context],
        )
        valid_block = wrapper.append_basic_block("guard.valid")
        invalid_block = wrapper.append_basic_block("guard.invalid")
        builder.cbranch(guard_result, valid_block, invalid_block)
        builder.position_at_end(invalid_block)
        builder.ret(self.ir.Constant(self.ir.IntType(32), 1))
        builder.position_at_end(valid_block)
        if mask_fn is not None:
            mask_llvm = self.function_map[("numeric", "fold_mask")]
            mask_values = [
                emitter._to_llvm(builder, arg, value)
                for arg, value in zip(action_args, common_args, strict=True)
            ]
            result = builder.call(
                mask_llvm,
                [*mask_values, emitter.current_api, emitter.current_context],
            )
            words = builder.extract_value(result, 0)
            for index in range(self.word_count):
                builder.store(
                    builder.extract_value(words, index),
                    builder.gep(output_ptr, [self.ir.Constant(self.ir.IntType(64), index)]),
                )
            builder.ret(self.ir.Constant(self.ir.IntType(32), 0))
        else:
            self._emit_fold_probe_loop(
                builder, wrapper, generator, output_ptr, action_args, guard_llvm, emitter
            )
        return wrapper

    def _add_generated_function(self, function):
        name = function_name(function)
        emitter = self.emitters["numeric"]
        argument_types = [emitter._type(arg.type) for arg in function_args(function)]
        argument_types.extend([self.api_ptr, self.voidptr])
        llvm_function = self.ir.Function(
            self.module,
            self.ir.FunctionType(emitter._type(result_type(function)), argument_types),
            name=f"propaq_numeric_{_identifier(name)}",
        )
        self.function_map[("numeric", name)] = llvm_function
        emitter.function_map = self.function_map
        _FunctionLowerer(emitter, function, llvm_function, "numeric").run()

    def _emit_fold_probe_loop(
        self, builder, wrapper, generator, output_ptr, action_args, guard_llvm, emitter
    ):
        ir = self.ir
        i32, i64 = ir.IntType(32), ir.IntType(64)
        for index in range(self.word_count):
            builder.store(ir.Constant(i64, 0), builder.gep(output_ptr, [ir.Constant(i64, index)]))
        preheader = builder.block
        header = wrapper.append_basic_block("fold.probe.header")
        body = wrapper.append_basic_block("fold.probe.body")
        latch = wrapper.append_basic_block("fold.probe.latch")
        after = wrapper.append_basic_block("fold.probe.exit")
        builder.branch(header)
        builder.position_at_end(header)
        index = builder.phi(i64, name="fold.bit")
        index.add_incoming(ir.Constant(i64, 0), preheader)
        builder.cbranch(
            builder.icmp_unsigned("<", index, ir.Constant(i64, self.logical_width)), body, after
        )
        builder.position_at_end(body)
        words = []
        for word_number in range(self.word_count):
            condition = builder.icmp_unsigned(
                "==", builder.lshr(index, ir.Constant(i64, 6)), ir.Constant(i64, word_number)
            )
            bit = builder.shl(ir.Constant(i64, 1), builder.and_(index, ir.Constant(i64, 63)))
            words.append(builder.select(condition, bit, ir.Constant(i64, 0)))
        source = _Term(_Bits(tuple(words), self.logical_width))
        args = [source, generator, ir.Constant(ir.DoubleType(), 0.0)]
        if len(action_args) == 4:
            args.append(
                _Complex(ir.Constant(ir.DoubleType(), 1.0), ir.Constant(ir.DoubleType(), 0.0))
            )
        call_values = [
            emitter._to_llvm(builder, arg, value)
            for arg, value in zip(action_args, args, strict=True)
        ]
        condition = builder.call(
            guard_llvm, [*call_values, emitter.current_api, emitter.current_context]
        )
        influenced = builder.not_(condition)
        word_index = builder.lshr(index, ir.Constant(i64, 6))
        bit_index = builder.and_(index, ir.Constant(i64, 63))
        current = emitter._select_word(
            builder,
            tuple(
                builder.load(builder.gep(output_ptr, [ir.Constant(i64, j)]))
                for j in range(self.word_count)
            ),
            word_index,
        )
        next_word = builder.or_(
            current,
            builder.select(
                influenced, builder.shl(ir.Constant(i64, 1), bit_index), ir.Constant(i64, 0)
            ),
        )
        builder.store(next_word, builder.gep(output_ptr, [word_index]))
        next_index = builder.add(index, ir.Constant(i64, 1))
        builder.branch(latch)
        builder.position_at_end(latch)
        builder.branch(header)
        index.add_incoming(next_index, latch)
        builder.position_at_end(after)
        builder.ret(ir.Constant(i32, 0))

    def _rotation_sign_wrapper(self):
        """
        Expose just the proven real sign, without batch copies or trig.
        """
        rotation = analyze_rotation(self.algebra)
        if rotation is None or self.fixed_action is None:
            return None
        ir = self.ir
        function = ir.Function(
            self.module,
            ir.FunctionType(ir.IntType(32), [self.wordptr, self.wordptr]),
            name="propaq_rotation_sign",
        )
        builder = ir.IRBuilder(function.append_basic_block("entry"))
        emitter = _Emitter(self.module, self.n_units, self.logical_width, self.word_count, 2)
        source = self._load_term(builder, function.args[0])
        generator = self._load_term(builder, function.args[1])
        guard = emitter._eval_return(rotation.guard, [source, generator], builder)
        sign = emitter._eval_return(rotation.sign, [source, generator], builder)
        if sign.type == ir.DoubleType():
            sign = builder.fptosi(sign, ir.IntType(32))
        else:
            sign = builder.trunc(sign, ir.IntType(32))
        builder.ret(builder.select(guard, ir.Constant(ir.IntType(32), 0), sign))
        return function

    def _fixed_action(self):
        if analyze_rotation(self.algebra) is None:
            return None
        try:
            return compile_batch(self.basis, self.n_units, algebra=self.raw_algebra)
        except LLVMCompileUnsupported:
            return None

    def _compile_engine(self) -> None:
        """
        Optimize the generated module and retain its machine code.
        """
        jit = jit_compile(str(self.module))
        self.engine = jit.engine
        self.module_ref = jit.module_ref
        self.target_machine = jit.target_machine

    def build(self) -> CompiledProgram:
        function_addresses = {
            name: self.engine.get_function_address(name) for name in self.llvm_functions
        }
        query_addresses = {
            name: self.engine.get_function_address(fn.name) for name, fn in self.queries.items()
        }
        action_address = self.engine.get_function_address(self.action_addresses["numeric"].name)
        symbolic_address = (
            self.engine.get_function_address(self.action_addresses["symbolic"].name)
            if "symbolic" in self.action_addresses
            else None
        )
        fold_address = (
            self.engine.get_function_address(self.fold_address.name)
            if self.fold_address is not None
            else None
        )
        if not action_address or any(not address for address in query_addresses.values()):
            raise RuntimeError("LLVM did not export one or more compiled entry points")
        if symbolic_address == 0:
            symbolic_address = None
        frame = clifford_frame(self.algebra) if self.frame_override is None else self.frame_override
        flags = _HAS_ACTION
        action = self.functions["conjugate"]
        if len(function_args(action)) == 4:
            flags |= _HAS_PHASE
        if symbolic_address is not None:
            flags |= _HAS_SYMBOLIC
        if "noise" in self.functions:
            flags |= _HAS_NOISE
        if "keep" in self.functions:
            flags |= _HAS_KEEP
        if "noise_key" in self.functions:
            flags |= _HAS_NOISE_KEY
        if frame:
            flags |= _SUPPORTS_FRAME
        if "product" in self.functions:
            flags |= _HAS_PRODUCT
        if "adjoint" in self.functions:
            flags |= _HAS_ADJOINT
        if analyze_rotation(self.algebra) is not None:
            flags |= _HAS_BINARY_ROTATION
        kind = basis_kind(self.basis)
        fixed = self.fixed_action
        identity = f"{self.basis.__module__}.{self.basis.__qualname__}"
        source_hash = self.source_hash
        target_fingerprint = repr(
            (
                RUNTIME_ABI_TAG,
                RUNTIME_ABI_VERSION,
                self.n_units,
                self.bits_per_unit,
                self.state_bits_per_unit,
                self.word_count,
                self.binding.llvm_version_info,
                self.binding.get_default_triple(),
                self.binding.get_host_cpu_name(),
                self.binding.get_host_cpu_features().flatten(),
                7,
                self.numeric_expansion_limit,
                self.symbols,
            )
        )
        fingerprint = hashlib.sha256(f"{source_hash}:{target_fingerprint}".encode()).hexdigest()
        positions = positions_per_weight(self.algebra)
        owner = (self.engine, self.module_ref, self.target_machine, fixed, self)
        return CompiledProgram(
            action_address,
            symbolic_address,
            query_addresses,
            function_addresses,
            fold_address,
            self.word_count,
            self.n_units,
            self.bits_per_unit,
            self.state_bits_per_unit,
            module_name(self.algebra),
            identity,
            kind,
            flags,
            source_hash,
            fingerprint,
            positions,
            str(self.module_ref),
            self.symbols,
            fixed,
            owner,
            self.engine.get_function_address(self.rotation_sign.name)
            if self.rotation_sign is not None
            else None,
        )


def lower_program(
    basis: type[Basis],
    n_units: int,
    symbols: Sequence[str] = (),
    clifford_frame: bool | None = None,
    *,
    algebra: ModuleOp | None = None,
) -> CompiledProgram:
    """
    Compile one basis specialization to retained native LLVM entry points.

    Args:
        basis: Basis class to compile.
        n_units: Number of basis units, at least 1.
        symbols: Names of symbolic angle parameters.
        clifford_frame: Override the Clifford frame capability of the algebra. Use `None` to
            keep the declared capability.
        algebra: Verified xDSL module of `basis`. The frontend compiles it if this value is
            `None`.

    Returns:
        The retained program with its entry point addresses and ABI metadata.

    Raises:
        ValueError: If `n_units` is not a positive integer.
        TypeError: If `clifford_frame` is neither a `bool` nor `None`.
        LLVMCompileUnsupported: If the algebra is outside the supported LLVM subset.
    """
    if algebra is None:
        from propaq.compiler.frontend import compile_basis

        algebra = compile_basis(basis)

    if isinstance(n_units, bool) or not isinstance(n_units, int) or n_units < 1:
        raise ValueError("n_units must be a positive integer")
    if clifford_frame is not None and not isinstance(clifford_frame, bool):
        raise TypeError("clifford_frame must be a boolean or None")
    return _LLVMProgramLowerer(algebra, basis, n_units, symbols, clifford_frame).build()
