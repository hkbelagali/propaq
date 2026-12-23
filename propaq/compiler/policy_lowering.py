"""
Lower verified policy IR to native scalar and batch entry points.
"""

from __future__ import annotations

from sys import float_info
from typing import Any

from xdsl.dialects.builtin import ModuleOp

from .codegen.llvm import _Bits
from .codegen.lowering import _FunctionLowerer, _ProgramEmitter
from .dialects import (
    BITS,
    BOOL,
    REAL,
    function_args,
    function_name,
    functions,
    literal,
    opcode,
    operands,
    result_type,
)
from .dialects.types import POLICY_MODEL, POLICY_TERM, UINT
from .policy_frontend import COEFFICIENT, KEY, _Parameters

SCALAR_SYMBOL = "propaq_policy_scalar"
BATCH_SYMBOL = "propaq_policy_batch"
BOUNDS_ERROR = 1
NONFINITE_FACTOR = 2
ARITHMETIC_ERROR = 3


class _PolicyEmitter(_ProgramEmitter):
    """
    Reuse numeric, mask, and structured lowering with a policy call context.
    """

    def __init__(
        self,
        module: Any,
        n_units: int,
        width: int,
        word_count: int,
        basis_kind: int,
        params: _Parameters,
    ) -> None:
        super().__init__(
            module,
            n_units,
            width,
            word_count,
            0,
            api_type=None,
            mode="policy",
            function_map={},
            callbacks={},
        )
        self.basis_kind = basis_kind
        self.params = params.schema
        self.i8 = self.ir.IntType(8)
        self.i8_ptr = self.i8.as_pointer()
        self.next_type = self.ir.FunctionType(self.i64, [self.i8_ptr, self.i64]).as_pointer()
        self.context_type = self.ir.LiteralStructType(
            [
                self.i64_ptr,
                self.i32,
                self.i32,
                self.i32,
                self.double_ptr,
                self.i64_ptr,
                self.i8_ptr,
                self.next_type,
            ]
        )
        self.exp = self.module.declare_intrinsic("llvm.exp", [self.double])
        self.pow_real = self.module.declare_intrinsic("llvm.pow", [self.double])
        self.fabs = self.module.declare_intrinsic("llvm.fabs", [self.double])

    def _type(self, attr):
        if attr in {POLICY_MODEL, POLICY_TERM}:
            return self.i1
        if attr == UINT:
            return self.i64
        return super()._type(attr)

    def _fail_when(self, builder, condition, code=1):
        # The shared mask and numeric emitter uses its own error codes.
        self._abort_when(builder, condition, ARITHMETIC_ERROR)

    def _abort_when(self, builder, condition, code):
        with builder.if_then(condition):
            builder.store(self._c(self.i32, code), self.current_context)
            builder.ret(self._c(builder.function.function_type.return_type, None))

    def _call_function(self, builder, name, args):
        result = super()._call_function(builder, name, args)
        with builder.if_then(
            builder.icmp_unsigned("!=", builder.load(self.current_context), self._c(self.i32, 0))
        ):
            builder.ret(self._c(builder.function.function_type.return_type, None))
        return result

    def _eval(self, value, env, builder):
        if value in env:
            return env[value]
        operation = opcode(value)
        if operation.startswith(("policy_", "u64_")) or operation in {"exp", "pow_real"}:
            arguments = [self._eval(operand, env, builder) for operand in operands(value)]
            if operation.startswith("policy_"):
                result = self._policy_value(builder, operation, arguments, literal(value))
            elif operation.startswith("u64_"):
                result = self._unsigned(builder, operation.removeprefix("u64_"), arguments)
            else:
                result = builder.call(self.exp if operation == "exp" else self.pow_real, arguments)
            env[value] = result
            return result
        if operation == "constant" and value.type == UINT:
            return self._c(self.i64, literal(value))
        return super()._eval(value, env, builder)

    def _word(self, builder, index):
        if self.width == 0:
            return self._c(self.i64, 0)
        key = builder.extract_value(self.current_api, 0)
        word = builder.load(builder.gep(key, [index]))
        final_bits = self.width % 64
        if final_bits:
            mask = self._c(self.i64, (1 << final_bits) - 1)
            masked_word = builder.and_(word, mask)
            last = builder.icmp_unsigned("==", index, self._c(self.i64, self.word_count - 1))
            return builder.select(last, masked_word, word)
        return word

    def _check_index(self, builder, index, length):
        invalid = builder.icmp_unsigned(">=", index, self._c(self.i64, length))
        self._abort_when(builder, invalid, BOUNDS_ERROR)

    def _policy_value(self, builder, operation, args, name):
        if operation in {"policy_key", "policy_identity"}:
            words = tuple(
                self._word(builder, self._c(self.i64, index)) for index in range(self.word_count)
            )
            value = _Bits(words, self.width)
            return value if operation == "policy_key" else builder.not_(self._any(builder, value))
        if operation == "policy_word":
            index = args[1]
            self._check_index(builder, index, self.word_count)
            return self._word(builder, index)
        field = {"policy_weight": 1, "policy_layer_index": 2, "policy_n_layers": 3}.get(operation)
        if field is not None:
            return builder.zext(builder.extract_value(self.current_api, field), self.i64)
        geometry = {
            "policy_n_units": self.n_units,
            "policy_n_bits": self.width,
            "policy_word_count": self.word_count,
            "policy_basis_kind": self.basis_kind,
        }
        if operation in geometry:
            return self._c(self.i64, geometry[operation])

        parameter = self.params[name]
        offset = self._c(self.i64, parameter.offset)
        if operation == "policy_next":
            state = builder.extract_value(self.current_api, 6)
            next_u64 = builder.extract_value(self.current_api, 7)
            return builder.call(next_u64, [state, offset])
        buffer = builder.extract_value(self.current_api, 4 if parameter.type == REAL else 5)
        if parameter.type == BITS:
            words = tuple(
                builder.load(builder.gep(buffer, [self._c(self.i64, parameter.offset + index)]))
                for index in range(self.word_count)
            )
            return _Bits(words, self.width)
        if operation == "policy_table":
            index = args[1]
            self._check_index(builder, index, parameter.length)
            offset = builder.add(offset, index)
        scalar = builder.load(builder.gep(buffer, [offset]))
        return builder.trunc(scalar, self.i1) if parameter.type == BOOL else scalar

    def _unsigned(self, builder, operation, args):
        word = args[0]
        if operation == "cast":
            return word
        if operation == "float":
            return builder.uitofp(word, self.double)
        if operation == "invert":
            return builder.not_(word)
        if operation == "hash":
            return self._splitmix64(builder, word)
        rhs = args[1]
        comparison = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
        if operation in comparison:
            return builder.icmp_unsigned(comparison[operation], word, rhs)
        if operation in {"shl", "shr"}:
            self._fail_when(builder, builder.icmp_unsigned(">=", rhs, self._c(self.i64, 64)))
        if operation in {"floordiv", "mod"}:
            self._fail_when(builder, builder.icmp_unsigned("==", rhs, self._c(self.i64, 0)))
        method = {
            "add": builder.add,
            "sub": builder.sub,
            "mul": builder.mul,
            "and": builder.and_,
            "or": builder.or_,
            "xor": builder.xor,
            "shl": builder.shl,
            "shr": builder.lshr,
            "floordiv": builder.udiv,
            "mod": builder.urem,
        }[operation]
        return method(word, rhs)

    def _splitmix64(self, builder, value):
        value = builder.add(value, self._c(self.i64, 0x9E3779B97F4A7C15))
        for shift, multiplier in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
            value = builder.xor(value, builder.lshr(value, self._c(self.i64, shift)))
            value = builder.mul(value, self._c(self.i64, multiplier))
        return builder.xor(value, builder.lshr(value, self._c(self.i64, 31)))

    def _make_functions(self, algebra):
        for fn in functions(algebra):
            name = function_name(fn)
            arguments = [self._type(arg.type) for arg in function_args(fn)]
            signature = self.ir.FunctionType(
                self._type(result_type(fn)), [*arguments, self.context_type, self.i32_ptr]
            )
            function = self.ir.Function(self.module, signature, name=f"policy.{name}")
            function.linkage = "internal"
            function.attributes.add("alwaysinline")
            self.function_map[(self.mode, name)] = function
        for fn in functions(algebra):
            function = self.function_map[(self.mode, function_name(fn))]
            _FunctionLowerer(self, fn, function, self.mode).run()

    def _make_scalar(self, entry: str):
        out_type = self.double if entry == "factor" else self.i8
        signature = self.ir.FunctionType(
            self.i32,
            [
                self.i64_ptr,
                self.i32,
                self.i32,
                self.i32,
                self.double,
                self.double_ptr,
                self.i64_ptr,
                self.i8_ptr,
                self.next_type,
                out_type.as_pointer(),
            ],
        )
        function = self.ir.Function(self.module, signature, name=SCALAR_SYMBOL)
        function.attributes.add("alwaysinline")
        key, weight, layer, total, magnitude, real, ints, state, next_u64, out = function.args
        builder = self.ir.IRBuilder(function.append_basic_block("entry"))
        context = self._c(self.context_type, self.ir.Undefined)
        for index, value in enumerate((key, weight, layer, total, real, ints, state, next_u64)):
            context = builder.insert_value(context, value, index)
        status = builder.alloca(self.i32)
        zero = self._c(self.i32, 0)
        builder.store(zero, status)
        args = [self._c(self.i1, 0), self._c(self.i1, 0)]
        if entry == "keep":
            args.append(magnitude)
        result = builder.call(self.function_map[(self.mode, entry)], [*args, context, status])
        code = builder.load(status)
        with builder.if_then(builder.icmp_unsigned("!=", code, zero)):
            builder.ret(code)
        if entry == "factor":
            absolute = builder.call(self.fabs, [result])
            finite = builder.fcmp_ordered("<=", absolute, self._c(self.double, float_info.max))
            with builder.if_then(builder.not_(finite)):
                builder.ret(self._c(self.i32, NONFINITE_FACTOR))
        else:
            result = builder.zext(result, self.i8)
        builder.store(result, out)
        builder.ret(zero)
        return function

    def _make_batch(self, scalar, dependencies):
        out_type = scalar.args[-1].type
        signature = self.ir.FunctionType(
            self.i32,
            [
                self.i64_ptr,
                self.i64,
                self.i32_ptr,
                self.i64,
                self.i32,
                self.i32,
                self.double_ptr,
                self.double_ptr,
                self.i64_ptr,
                self.i8_ptr,
                self.next_type,
                out_type,
            ],
        )
        function = self.ir.Function(self.module, signature, name=BATCH_SYMBOL)
        (
            keys,
            stride,
            weights,
            length,
            layer,
            total,
            magnitudes,
            real,
            ints,
            state,
            next_u64,
            out,
        ) = function.args
        start = function.append_basic_block("entry")
        header = function.append_basic_block("batch.header")
        body = function.append_basic_block("batch.body")
        end = function.append_basic_block("batch.end")
        builder = self.ir.IRBuilder(start)
        builder.branch(header)
        builder.position_at_end(header)
        row = builder.phi(self.i64, "row")
        row.add_incoming(self._c(self.i64, 0), start)
        builder.cbranch(builder.icmp_unsigned("<", row, length), body, end)
        builder.position_at_end(body)
        key = builder.gep(keys, [builder.mul(row, stride)]) if dependencies & KEY else keys
        weight = builder.load(builder.gep(weights, [row]))
        magnitude = self._c(self.double, 0.0)
        if dependencies & COEFFICIENT:
            magnitude = builder.load(builder.gep(magnitudes, [row]))
        output = builder.gep(out, [row])
        code = builder.call(
            scalar, [key, weight, layer, total, magnitude, real, ints, state, next_u64, output]
        )
        with builder.if_then(builder.icmp_unsigned("!=", code, self._c(self.i32, 0))):
            builder.ret(code)
        next_row = builder.add(row, self._c(self.i64, 1))
        row.add_incoming(next_row, builder.block)
        builder.branch(header)
        builder.position_at_end(end)
        builder.ret(self._c(self.i32, 0))

    def _build_policy(self, algebra: ModuleOp, entry: str, dependencies: int) -> str:
        self._make_functions(algebra)
        scalar = self._make_scalar(entry)
        self._make_batch(scalar, dependencies)
        return str(self.module)


def _lower_policy(
    algebra: ModuleOp,
    entry: str,
    params: _Parameters,
    dependencies: int,
    n_units: int,
    width: int,
    word_count: int,
    basis_kind: int,
    triple: str,
) -> str:
    from llvmlite import ir

    module = ir.Module(name="propaq_policy")
    module.triple = triple
    emitter = _PolicyEmitter(module, n_units, width, word_count, basis_kind, params)
    return emitter._build_policy(algebra, entry, dependencies)
