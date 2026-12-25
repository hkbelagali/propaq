"""
Import policy methods and verify their native storage and effect contracts.
"""

from __future__ import annotations

import ast
import inspect
import math
import operator
from dataclasses import dataclass
from numbers import Integral, Real
from types import FunctionType, MemberDescriptorType
from typing import Literal

from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.ir import Attribute
from xdsl.utils.exceptions import VerifyException

from propaq.bits import BitMask
from propaq.policies import (
    U64,
    CompiledNoise,
    CompiledTruncator,
    PolicyBasisKind,
    PolicyCompileError,
    PolicyCounter,
    splitmix64,
    u64,
)

from .dialects import (
    BITS,
    BOOL,
    INT,
    REAL,
    emit_value,
    function_args,
    function_name,
    functions,
    literal,
    make_module,
    make_value,
    opcode,
    result_type,
    verify_program,
)
from .dialects.ops import POLICY_OP_TYPES
from .dialects.types import POLICY_MODEL, POLICY_TERM, UINT
from .frontend import _Frontend

Model = CompiledNoise | CompiledTruncator
KEY, LAYER, STATE, COEFFICIENT = 1, 2, 4, 8
_TERM_FIELDS = frozenset(
    name.removeprefix("policy_")
    for name, signature in POLICY_OP_TYPES.items()
    if signature[0] == (POLICY_TERM,)
)
_COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge"}
_SCALARS = {BOOL, INT, REAL, UINT}
_POLICY_VALUES = _SCALARS | {BITS}
_INTRINSICS = {
    math.exp: "exp",
    math.sin: "sin",
    math.cos: "cos",
    math.sqrt: "sqrt",
}
_POLICY_OPS = {
    "constant",
    "call",
    "width",
    "mask",
    "slice",
    "bit",
    "count",
    "any",
    "to_int",
    "prefix_parity",
    "interleave",
    "sin",
    "cos",
    "sqrt",
    "not",
    "neg",
    "invert",
    "cast",
    "add",
    "sub",
    "mul",
    "div",
    "floordiv",
    "mod",
    "and",
    "or",
    "xor",
    "shl",
    "shr",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "if",
    "loop",
    "return",
    "yield",
    "unreachable",
    *POLICY_OP_TYPES,
}


@dataclass(frozen=True)
class _Parameter:
    kind: Literal["scalar", "mask", "table", "counter"]
    type: Attribute
    offset: int
    length: int


@dataclass
class _Parameters:
    schema: dict[str, _Parameter]
    reals: list[float]
    words: list[int]
    counters: list[int]


def _scalar(value: object) -> tuple[Attribute, int | float]:
    if isinstance(value, bool):
        return BOOL, int(value)
    if isinstance(value, Integral):
        integer = operator.index(value)
        if isinstance(value, U64) or integer >= 1 << 63:
            if not 0 <= integer < 1 << 64:
                raise ValueError("unsigned parameters must fit in u64")
            return UINT, integer
        if integer < -(1 << 63):
            raise ValueError("signed parameters must fit in i64")
        return INT, integer % (1 << 64)
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("real parameters must be finite")
        return REAL, number
    raise TypeError("expected a boolean, signed integer, unsigned word, or finite real number")


class _PolicyFrontend(_Frontend):
    """
    Extend the structured frontend with typed policy inputs and effects.
    """

    error_type = PolicyCompileError
    method_family = "policy"
    return_types = {"factor": REAL, "keep": BOOL}

    def __init__(self, model: Model, width: int, word_count: int) -> None:
        super().__init__(type(model))
        self.model = model
        self.width = width
        self.word_count = word_count
        self.params = _Parameters({}, [], [], [])

    def _parameter(self, node: ast.AST, name: str) -> _Parameter:
        schema = self.params.schema
        if name in schema:
            return schema[name]
        try:
            value = inspect.getattr_static(self.model, name)
            if isinstance(value, MemberDescriptorType):
                value = value.__get__(self.model, type(self.model))
            param = self._bind_parameter(value)
        except (AttributeError, OverflowError, TypeError, ValueError) as exc:
            self._error(node, f"invalid parameter {name!r}. {exc}")
        schema[name] = param
        return param

    def _bind_parameter(self, value: object) -> _Parameter:
        if isinstance(value, PolicyCounter):
            index = len(self.params.counters)
            self.params.counters.append(value.initial)
            return _Parameter("counter", UINT, index, 1)
        if isinstance(value, BitMask):
            if value.n_bits != self.width:
                raise ValueError(f"bitmask width must equal the key width {self.width}")
            offset = len(self.params.words)
            bits = value.to_int()
            self.params.words.extend(
                int(u64(bits >> (64 * word))) for word in range(self.word_count)
            )
            return _Parameter("mask", BITS, offset, self.word_count)
        if isinstance(value, list | tuple):
            table = tuple(_scalar(item) for item in value)
            item_type = table[0][0] if table else REAL
            if any(typ != item_type for typ, _ in table):
                raise ValueError("table items must have one scalar type")
            index = self._store(item_type, [item for _, item in table])
            return _Parameter("table", item_type, index, len(table))
        typ, scalar = _scalar(value)
        return _Parameter("scalar", typ, self._store(typ, [scalar]), 1)

    def _store(self, typ: Attribute, values: list[int | float]) -> int:
        if typ == REAL:
            offset = len(self.params.reals)
            self.params.reals.extend(float(value) for value in values)
        else:
            offset = len(self.params.words)
            self.params.words.extend(int(value) for value in values)
        return offset

    def _expression(self, node, env):
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is int and 1 << 63 <= value < 1 << 64:
                return make_value("constant", UINT, value=value, location=self._loc(node))
            if isinstance(value, float) and not math.isfinite(value):
                self._error(node, "real constants must be finite")
            if isinstance(value, complex):
                self._error(node, "policy values must be real, integer, boolean, or bitmask")
        if isinstance(node, ast.Name) and node.id not in env:
            constant = self.globals.get(node.id)
            if isinstance(constant, U64 | PolicyBasisKind):
                typ = UINT if isinstance(constant, U64) else INT
                return make_value("constant", typ, value=int(constant), location=self._loc(node))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if self.globals.get(node.value.id) is PolicyBasisKind and node.value.id not in env:
                tag = PolicyBasisKind.__members__.get(node.attr)
                if tag is not None:
                    return make_value("constant", INT, value=int(tag), location=self._loc(node))
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
            and node.operand.value == 1 << 63
        ):
            return make_value("constant", INT, value=-(1 << 63), location=self._loc(node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            operand = self._expression(node.operand, env)
            if operand.type == UINT:
                return make_value("u64_invert", UINT, (operand,), location=self._loc(node))
        return super()._expression(node, env)

    def _coerce(self, value, target, node):
        if value.type == UINT and target == REAL:
            return make_value("u64_float", REAL, (value,), location=self._loc(node))
        if target == UINT and value.type == INT and opcode(value) == "constant":
            if literal(value) >= 0:
                return make_value("constant", UINT, value=literal(value), location=self._loc(node))
        return super()._coerce(value, target, node)

    def _attribute_value(self, node, receiver):
        loc = self._loc(node)
        if receiver.type == POLICY_TERM:
            name = "identity" if node.attr == "is_identity" else node.attr
            if name in _TERM_FIELDS:
                op = f"policy_{name}"
                return make_value(op, POLICY_OP_TYPES[op][1][0], (receiver,), location=loc)
        if receiver.type == POLICY_MODEL:
            param = self._parameter(node, node.attr)
            if param.kind not in {"scalar", "mask"}:
                self._error(node, "use an index for a table or next_u64() for a counter")
            return make_value("policy_param", param.type, (receiver,), node.attr, location=loc)
        return super()._attribute_value(node, receiver)

    def _expression_statement(self, node, env, block):
        if not isinstance(node.value, ast.Call):
            return False
        value = self._expression(node.value, env)
        emit_value(block, value)
        return True

    def _subscript(self, node, env):
        if isinstance(node.value, ast.Attribute):
            member = node.value
            receiver = self._expression(member.value, env)
            if receiver.type == POLICY_TERM and member.attr == "words":
                op, typ, name = "policy_word", UINT, None
            elif receiver.type == POLICY_MODEL:
                param = self._parameter(member, member.attr)
                if param.kind != "table":
                    return self._subscript_value(node, self._attribute_value(member, receiver), env)
                op, typ, name = "policy_table", param.type, member.attr
            else:
                return self._subscript_value(node, self._attribute_value(member, receiver), env)
            index = self._coerce(self._expression(node.slice, env), INT, node)
            return make_value(op, typ, (receiver, index), name, self._loc(node))
        return super()._subscript(node, env)

    def _binary_value(self, op, a, b, node):
        loc = self._loc(node)
        if op == "pow" and {a.type, b.type} <= _SCALARS:
            args = tuple(self._coerce(value, REAL, node) for value in (a, b))
            return make_value("pow_real", REAL, args, location=loc)
        if UINT in {a.type, b.type} and {a.type, b.type} <= _SCALARS:
            if REAL in {a.type, b.type} or op == "div":
                args = [self._coerce(value, REAL, node) for value in (a, b)]
                return super()._binary_value(op, *args, node)
            if op in {"shl", "shr"}:
                a = self._coerce(a, UINT, node)
                if b.type != UINT:
                    b = make_value("u64_cast", UINT, (self._coerce(b, INT, node),), location=loc)
            else:
                a, b = (self._coerce(value, UINT, node) for value in (a, b))
            return make_value(f"u64_{op}", UINT, (a, b), location=loc)
        return super()._binary_value(op, a, b, node)

    def _comparison_value(self, op, a, b, node):
        if op in _COMPARISONS and UINT in {a.type, b.type} and {a.type, b.type} <= _SCALARS:
            if REAL in {a.type, b.type}:
                args = [self._coerce(value, REAL, node) for value in (a, b)]
                return super()._comparison_value(op, *args, node)
            args = tuple(self._coerce(value, UINT, node) for value in (a, b))
            return make_value(f"u64_{op}", BOOL, args, location=self._loc(node))
        return super()._comparison_value(op, a, b, node)

    def _call(self, node, env):
        callee = node.func
        loc = self._loc(node)
        target = None
        if isinstance(callee, ast.Name) and callee.id not in env:
            target = self.globals.get(
                callee.id, {"float": float, "len": len, "pow": pow}.get(callee.id)
            )
        elif isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            module = self.globals.get(callee.value.id)
            if module is math and callee.value.id not in env:
                target = getattr(math, callee.attr, None)
        if len(node.args) == 1 and not node.keywords:
            arg = node.args[0]
            if target is len and isinstance(arg, ast.Attribute) and arg.attr == "words":
                receiver = self._expression(arg.value, env)
                if receiver.type == POLICY_TERM:
                    return make_value("policy_word_count", INT, (receiver,), location=loc)
            if target is float or target is u64 or target is splitmix64:
                value = self._expression(arg, env)
                if target is float:
                    return self._coerce(value, REAL, node)
                if value.type != UINT:
                    signed = self._coerce(value, INT, node)
                    value = make_value("u64_cast", UINT, (signed,), location=loc)
                if target is splitmix64:
                    return make_value("u64_hash", UINT, (value,), location=loc)
                return value
            intrinsic = next((name for fn, name in _INTRINSICS.items() if target is fn), None)
            if intrinsic is not None:
                value = self._coerce(self._expression(arg, env), REAL, node)
                return make_value(intrinsic, REAL, (value,), location=loc)
        if (target is pow or target is math.pow) and len(node.args) == 2 and not node.keywords:
            a, b = (self._expression(arg, env) for arg in node.args)
            return self._binary_value("pow", a, b, node)
        if (
            isinstance(callee, ast.Attribute)
            and callee.attr == "next_u64"
            and isinstance(callee.value, ast.Attribute)
            and not node.args
            and not node.keywords
        ):
            counter = callee.value
            receiver = self._expression(counter.value, env)
            if receiver.type == POLICY_MODEL:
                param = self._parameter(counter, counter.attr)
                if param.kind != "counter":
                    self._error(node, "next_u64() requires a PolicyCounter parameter")
                return make_value("policy_next", UINT, (receiver,), counter.attr, loc)
        return super()._call(node, env)

    def _method_call(self, node, receiver, args):
        if receiver.type == POLICY_MODEL:
            name = node.func.attr
            if not isinstance(inspect.getattr_static(self.basis, name, None), FunctionType):
                self._error(node, f"policy helper {name!r} must be an ordinary instance method")
            _, result = self._method(name, [POLICY_MODEL, *(arg.type for arg in args)])
            return make_value("call", result, (receiver, *args), name, self._loc(node))
        return super()._method_call(node, receiver, args)


def _verify_policy(module: ModuleOp, entry: str, params: _Parameters) -> int:
    verify_program(module)
    function_map = {function_name(function): function for function in functions(module)}
    arguments = (
        (POLICY_MODEL, POLICY_TERM, REAL) if entry == "keep" else (POLICY_MODEL, POLICY_TERM)
    )
    root = function_map[entry]
    if tuple(arg.type for arg in function_args(root)) != arguments:
        raise VerifyException(f"incorrect signature for policy entry {entry}")
    if result_type(root) != _PolicyFrontend.return_types[entry]:
        raise VerifyException(f"incorrect return type for policy entry {entry}")

    dependencies = COEFFICIENT if entry == "keep" and bool(function_args(root)[2].uses) else 0
    parameter_ops = {
        "policy_param": {"scalar", "mask"},
        "policy_table": {"table"},
        "policy_next": {"counter"},
    }
    for function in function_map.values():
        if result_type(function) not in _POLICY_VALUES:
            raise VerifyException(f"unsupported policy result type {result_type(function)}")
        for operation in function.body.walk():
            op = operation.name.removeprefix("propaq.")
            if op not in _POLICY_OPS:
                raise VerifyException(f"operation {operation.name} is unsupported in a policy")
            if op in {"policy_key", "policy_word", "policy_identity"}:
                dependencies |= KEY
            if op in {"policy_layer_index", "policy_n_layers"}:
                dependencies |= LAYER
            if op == "policy_next":
                dependencies |= STATE
            if op in parameter_ops:
                value = operation.results[0]
                binding = params.schema.get(literal(value))
                if (
                    binding is None
                    or binding.kind not in parameter_ops[op]
                    or binding.type != value.type
                ):
                    raise VerifyException(f"invalid binding for {op}")
    return dependencies


def _import_policy(
    model: Model, bits_per_unit: int, width: int, word_count: int
) -> tuple[ModuleOp, str, _Parameters, int]:
    frontend = _PolicyFrontend(model, width, word_count)
    if isinstance(model, CompiledNoise):
        entry = "factor"
        args = [POLICY_MODEL, POLICY_TERM]
    else:
        entry = "keep"
        args = [POLICY_MODEL, POLICY_TERM, REAL]
    frontend._method(entry, args)
    module = make_module("policy", bits_per_unit, frontend.functions)
    module.attributes["propaq.policy_entry"] = StringAttr(entry)
    module.attributes["propaq.policy_parameters"] = StringAttr(
        repr(
            tuple(
                (name, param.kind, str(param.type), param.offset, param.length)
                for name, param in frontend.params.schema.items()
            )
        )
    )
    try:
        dependencies = _verify_policy(module, entry, frontend.params)
    except VerifyException as exc:
        raise PolicyCompileError(f"{type(model).__name__}.{entry}. {exc}") from exc
    return module, entry, frontend.params, dependencies
