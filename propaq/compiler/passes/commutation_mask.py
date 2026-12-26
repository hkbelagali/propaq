"""
Construct SSA commutation masks by transposing proven binary linear expressions.
"""

from xdsl.dialects.builtin import ModuleOp
from xdsl.dialects.func import FuncOp
from xdsl.ir import Block, BlockArgument, SSAValue

from propaq.compiler.dialects import (
    BITS,
    BOOL,
    INT,
    bits_per_unit,
    emit_value,
    function_args,
    function_name,
    functions,
    literal,
    make_function,
    make_if,
    make_return,
    make_value,
    make_yield,
    opcode,
    operands,
)
from propaq.compiler.passes.analysis import _degree, _expand, _GateFacts, _variables


class _LinearMask:
    def __init__(self, algebra, action):
        self.facts = _GateFacts(algebra, action)
        self.arguments = function_args(action)
        self.block = Block(arg_types=[arg.type for arg in self.arguments])
        self.bindings = dict(zip(self.arguments, self.block.args))
        units = self.value("units", INT, self.bindings[self.facts.generator])
        self.width = self.value("mul", INT, units, self.constant(bits_per_unit(algebra)))
        self.zero = self.value("mask", BITS, self.constant(0), self.width)

    def constant(self, value):
        return self.value("constant", INT, data=value)

    def value(self, name, typ, *args, data=None):
        return emit_value(self.block, make_value(name, typ, tuple(args), value=data))

    def independent(self, node):
        return self.facts.source not in _variables(node)

    def original(self, node):
        return emit_value(self.block, _expand(node, self.facts.functions, self.bindings))

    def select(self, condition, yes, no):
        then_block, else_block = Block(), Block()
        then_block.add_op(make_yield([yes]))
        else_block.add_op(make_yield([no]))
        operation = make_if(condition, then_block, else_block, [yes.type])
        self.block.add_op(operation)
        return operation.results[0]

    def mask(self, node, *, alternating=False):
        shape = self.facts.space(node)
        if shape is None or min(shape) < 0:
            raise ValueError("mask width is not a nonnegative affine expression")
        a, b = shape
        units = self.value("units", INT, self.bindings[self.facts.generator])
        width = self.value(
            "add", INT, self.value("mul", INT, units, self.constant(a)), self.constant(b)
        )
        if alternating:
            width = self.value("floordiv", INT, width, self.constant(2))
        zero = self.value("mask", BITS, self.constant(0), width)
        ones = self.value("invert", BITS, zero)
        return self.value("interleave", BITS, ones, zero) if alternating else ones

    def scalar(self, node):
        if self.independent(node):
            return self.zero
        op, args = opcode(node), operands(node)
        if op == "count":
            return self.pull(args[0], self.mask(args[0]))
        if op == "count_stride" and tuple(literal(arg) for arg in args[1:]) == (0, 2):
            return self.pull(args[0], self.mask(args[0], alternating=True))
        if op in {"cast", "neg"}:
            return self.scalar(args[0])
        if op == "mod" and opcode(args[1]) == "constant" and literal(args[1]) == 2:
            return self.scalar(args[0])
        if op in {"add", "sub", "xor"}:
            return self.value("xor", BITS, self.scalar(args[0]), self.scalar(args[1]))
        if op in {"mul", "and", "or"}:
            a, b = args
            if self.independent(a):
                a, b = b, a
            if self.independent(b):
                bit = self.value("and", INT, self.original(b), self.constant(1))
                condition = self.value("eq", BOOL, bit, self.constant(0 if op == "or" else 1))
                return self.select(condition, self.scalar(a), self.zero)
        raise ValueError("unsupported scalar transpose")

    def pull(self, node, cotangent):
        if self.independent(node):
            width = self.value("width", INT, cotangent)
            return self.value("mask", BITS, self.constant(0), width)
        op, args = opcode(node), operands(node)
        if op == "bits" and isinstance(args[0], BlockArgument) and args[0] == self.facts.source:
            return cotangent
        if op == "xor":
            return self.value(
                "xor", BITS, self.pull(args[0], cotangent), self.pull(args[1], cotangent)
            )
        if op == "invert":
            return self.pull(args[0], cotangent)
        if op in {"and", "or"}:
            a, b = args
            if self.independent(a):
                a, b = b, a
            if self.independent(b):
                weight = self.original(b)
                if op == "or":
                    weight = self.value("invert", BITS, weight)
                return self.pull(a, self.value("and", BITS, cotangent, weight))
        if op in {"shl", "shr"} and self.independent(args[1]):
            weight = self.value(
                "shl" if op == "shr" else "shr", BITS, cotangent, self.original(args[1])
            )
            return self.pull(args[0], weight)
        if op == "prefix_parity":
            prefix = self.value("prefix_parity", BITS, cotangent)
            suffix = self.value("xor", BITS, prefix, cotangent)
            count = self.value("count", INT, cotangent)
            parity = self.value("and", INT, count, self.constant(1))
            condition = self.value("eq", BOOL, parity, self.constant(1))
            weight = self.select(condition, self.value("invert", BITS, suffix), suffix)
            return self.pull(args[0], weight)
        if op == "slice":
            mask, start, stop, step = args
            shape = self.facts.space(mask)
            if (
                shape is not None
                and min(shape) >= 0
                and shape[0] % 2 == shape[1] % 2 == 0
                and self.facts.affine(stop) == shape
                and opcode(start) == opcode(step) == "constant"
                and literal(start) in (0, 1)
                and literal(step) == 2
            ):
                width = self.value("width", INT, cotangent)
                zero = self.value("mask", BITS, self.constant(0), width)
                weight = self.value("interleave", BITS, cotangent, zero)
                weight = self.value("shl", BITS, weight, self.constant(literal(start)))
                return self.pull(mask, weight)
        raise ValueError("unsupported bitmask transpose")


def linear_mask(algebra: ModuleOp, predicate: SSAValue) -> FuncOp | None:
    """
    Return a typed mask function when every operation has a proven transpose.
    """
    action = next(fn for fn in functions(algebra) if function_name(fn) == "conjugate")
    builder = _LinearMask(algebra, action)
    try:
        predicate = _expand(predicate, builder.facts.functions)
        if opcode(predicate) not in {"eq", "ne"}:
            return None
        left, right = operands(predicate)
        if opcode(left) == "constant":
            left, right = right, left
        if opcode(right) != "constant" or literal(right) not in (0, 1):
            return None
        if _degree(left, builder.facts.source) > 1:
            return None
        predicate = builder.facts.inline(predicate)
        if not builder.facts.total(predicate):
            return None
        left, right = operands(predicate)
        if opcode(left) == "constant":
            left = right
        result = builder.scalar(left)
        builder.block.add_op(make_return([result]))
        function = make_function(
            "__propaq_commutation_mask",
            [arg.name_hint for arg in builder.arguments],
            [arg.type for arg in builder.arguments],
            BITS,
            builder.block,
        )
        function.verify()
        return function
    except (KeyError, ValueError):
        return None
