"""
Conservative SSA index proofs and gate partial evaluation.
"""

from typing import Any

from xdsl.dialects.builtin import ModuleOp
from xdsl.dialects.func import FuncOp
from xdsl.ir import BlockArgument, OpResult, SSAValue

from propaq.compiler.dialects import (
    BITS,
    BOOL,
    COMPLEX,
    INT,
    REAL,
    TERM,
    VALUE_OPS,
    bits_per_unit,
    function_name,
    functions,
    literal,
    make_value,
    opcode,
    operands,
)


def _variables(value):
    if isinstance(value, BlockArgument):
        return {value}
    return set().union(*(_variables(arg) for arg in operands(value)))


def _expand(value, functions, bindings=None):
    bindings = bindings or {}
    if value in bindings:
        return bindings[value]
    if isinstance(value, BlockArgument) or opcode(value) not in VALUE_OPS:
        return value
    args = tuple(_expand(arg, functions, bindings) for arg in operands(value))
    if opcode(value) == "call":
        fn = functions[literal(value)]
        block = fn.body.block
        returns = [op for op in block.ops if op.name == "propaq.return"]
        if len(returns) != 1 or any(op.regions for op in block.ops):
            raise ValueError("not a straight-line expression")
        result = returns[0].operands[0]
        reachable = set()

        def visit(v):
            if isinstance(v, OpResult) and v.owner not in reachable:
                reachable.add(v.owner)
                for arg in v.owner.operands:
                    visit(arg)

        visit(result)
        if any(op.results and op not in reachable for op in block.ops):
            raise ValueError("cannot discard an eager operation during inlining")
        if any(arg not in _variables(result) for arg in block.args):
            raise ValueError("cannot discard an argument during inlining")
        return _expand(result, functions, dict(zip(block.args, args)))
    return make_value(opcode(value), value.type, args, value=literal(value))


class _GateFacts:
    def __init__(self, algebra, function):
        self.functions = {function_name(fn): fn for fn in functions(algebra)}
        self.source = function.body.block.args[0]
        self.terms = {arg for arg in function.body.block.args if arg.type == TERM}
        self.generator = next(
            (arg for arg in function.body.block.args[1:] if arg.type == TERM), self.source
        )
        self.angle = next((arg for arg in function.body.block.args if arg.type == REAL), None)
        self.bits = bits_per_unit(algebra)
        self.units = max(1, 4096 // self.bits)

    def affine(self, node):
        if opcode(node) == "constant" and node.type == INT:
            return (0, literal(node))
        if (
            opcode(node) == "units"
            and isinstance(operands(node)[0], BlockArgument)
            and (operands(node)[0] in self.terms)
        ):
            return (1, 0)
        if opcode(node) in {"add", "sub", "mul"}:
            a, b = (self.affine(arg) for arg in operands(node))
            if a is None or b is None:
                return None
            if opcode(node) == "add":
                return (a[0] + b[0], a[1] + b[1])
            if opcode(node) == "sub":
                return (a[0] - b[0], a[1] - b[1])
            if a[0] == 0:
                return (a[1] * b[0], a[1] * b[1])
            if b[0] == 0:
                return (b[1] * a[0], b[1] * a[1])
        return None

    def space(self, node):
        if (
            opcode(node) == "bits"
            and isinstance(operands(node)[0], BlockArgument)
            and (operands(node)[0] in self.terms)
        ):
            return (self.bits, 0)
        if opcode(node) in {"invert", "prefix_parity", "shl", "shr"}:
            return self.space(operands(node)[0])
        if opcode(node) == "mask":
            return self.affine(operands(node)[1])
        if opcode(node) in {"and", "or", "xor", "interleave"}:
            a, b = (self.space(arg) for arg in operands(node))
            if a is not None and a == b:
                return (2 * a[0], 2 * a[1]) if opcode(node) == "interleave" else a
        if opcode(node) == "slice":
            source = self.space(operands(node)[0])
            start, stop, step = operands(node)[1:]
            if (
                source is not None
                and opcode(start) == opcode(step) == "constant"
                and (literal(step) > 0)
                and (self.affine(stop) == source)
                and (source[0] % literal(step) == 0)
                and (0 <= literal(start) <= source[0] + source[1])
            ):
                return (
                    source[0] // literal(step),
                    -((literal(start) - source[1]) // literal(step)),
                )
        return None

    def bounds(self, node):
        affine = self.affine(node)
        if affine is not None:
            a, b = affine
            low, high = sorted((a + b, a * self.units + b))
            return (low, high) if -(1 << 63) <= low <= high < 1 << 63 else None
        if opcode(node) in {"count", "count_stride"}:
            shape = self.space(operands(node)[0])
            if shape is not None:
                return (0, max(shape[0] + shape[1], shape[0] * self.units + shape[1]))
        if opcode(node) == "cast" and operands(node)[0].type == INT:
            return self.bounds(operands(node)[0])
        if opcode(node) in {
            "add",
            "sub",
            "mul",
            "mod",
            "floordiv",
            "shr",
            "shl",
            "and",
            "or",
            "xor",
        }:
            a, b = (self.bounds(arg) for arg in operands(node))
            if a is None or b is None:
                return None
            if opcode(node) == "add":
                result = (a[0] + b[0], a[1] + b[1])
            elif opcode(node) == "sub":
                result = (a[0] - b[1], a[1] - b[0])
            elif opcode(node) == "mul":
                products = [x * y for x in a for y in b]
                result = (min(products), max(products))
            elif opcode(node) in {"mod", "floordiv"} and b[0] == b[1] and (b[0] > 0):
                result = (0, b[0] - 1) if opcode(node) == "mod" else (a[0] // b[0], a[1] // b[0])
            elif opcode(node) in {"shr", "shl"} and b[0] == b[1] and (0 <= b[0] < 64):
                result = (
                    (a[0] >> b[0], a[1] >> b[0])
                    if opcode(node) == "shr"
                    else (-(1 << 63), (1 << 63) - 1)
                )
            elif opcode(node) == "and" and b[0] == b[1] and (b[0] >= 0):
                result = (0, b[0])
            elif opcode(node) in {"and", "or", "xor"}:
                result = (-(1 << 63), (1 << 63) - 1)
            else:
                return None
            if -(1 << 63) <= result[0] <= result[1] < 1 << 63:
                return result
        return None

    def total(self, node):
        if opcode(node) == "constant":
            return True
        if isinstance(node, BlockArgument):
            return node in self.terms | {self.angle}
        if not all(self.total(arg) for arg in operands(node)):
            return False
        if opcode(node) in {"bits", "units"}:
            return isinstance(operands(node)[0], BlockArgument) and operands(node)[0] in self.terms
        if opcode(node) == "width":
            return self.space(operands(node)[0]) is not None
        if node.type == BITS:
            shape = self.space(node)
            if shape is None:
                return False
            if opcode(node) == "mask":
                bound = self.bounds(operands(node)[0])
                minimum = min(shape[0] + shape[1], shape[0] * self.units + shape[1])
                return (
                    bound is not None
                    and bound[0] >= 0
                    and (bound[1].bit_length() <= minimum)
                    and (shape[0] >= 0)
                    and (shape[1] <= self.bits - shape[0])
                    and (shape[0] <= self.bits)
                )
            if opcode(node) in {"shl", "shr"}:
                count = self.bounds(operands(node)[1])
                return count is not None and count[0] >= 0
            if opcode(node) == "interleave":
                return shape[0] <= self.bits and shape[1] <= self.bits - shape[0]
            return opcode(node) in {"and", "or", "xor", "slice", "invert", "prefix_parity"}
        if opcode(node) == "with_bits":
            return (
                isinstance(operands(node)[0], BlockArgument)
                and operands(node)[0] in self.terms
                and (self.space(operands(node)[1]) == (self.bits, 0))
            )
        if node.type == INT:
            return self.bounds(node) is not None
        if node.type == BOOL:
            return opcode(node) in {
                "any",
                "any_stride",
                "eq",
                "ne",
                "lt",
                "le",
                "gt",
                "ge",
                "all",
                "not",
            }
        return opcode(node) in {
            "cast",
            "neg",
            "add",
            "sub",
            "mul",
            "div",
            "sin",
            "cos",
            "sqrt",
        } and node.type in {REAL, COMPLEX}

    def gate_only(self, node):
        if isinstance(node, BlockArgument):
            return node in {self.generator, self.angle}
        if opcode(node) in {"units", "width"}:
            return self.total(node)
        if opcode(node) == "with_bits":
            return self.total(node) and self.gate_only(operands(node)[1])
        return all(self.gate_only(arg) for arg in operands(node))

    def inline(self, node):
        if isinstance(node, BlockArgument) or opcode(node) not in VALUE_OPS:
            return node
        args = tuple(self.inline(arg) for arg in operands(node))
        node = make_value(opcode(node), node.type, args, literal(node))
        call = node
        if opcode(node) in {"product", "adjoint"} and all(
            opcode(arg) == "promote" and operands(arg)[0].type == TERM for arg in args
        ):
            call = make_value(
                "call", node.type, tuple(operands(arg)[0] for arg in args), opcode(node)
            )
        if opcode(call) == "call":
            try:
                return self.inline(_expand(call, self.functions))
            except (KeyError, ValueError):
                return node
        if opcode(node) == "bits" and opcode(args[0]) == "with_bits" and self.total(args[0]):
            return operands(args[0])[1]
        if opcode(node) == "units" and self.total(node):
            return make_value("units", INT, (self.generator,))
        if opcode(node) == "width" and self.total(node):
            a, b = self.space(args[0])
            units = make_value("units", INT, (self.generator,))
            value = make_value("mul", INT, (units, make_value("constant", INT, value=a)))
            return (
                make_value("add", INT, (value, make_value("constant", INT, value=b)))
                if b
                else value
            )
        if opcode(node) in {"count", "any"} and args[0].type == BITS:
            projection = self.projection(args[0])
            if projection is not None:
                mask, _ = projection
                return make_value(
                    "count_stride" if opcode(node) == "count" else "any_stride",
                    node.type,
                    (
                        mask,
                        make_value("constant", INT, value=0),
                        make_value("constant", INT, value=2),
                    ),
                )
        if opcode(node) == "slice" and opcode(args[0]) == "xor" and self.total(node):
            return make_value(
                "xor",
                BITS,
                tuple(
                    self.inline(make_value("slice", BITS, (arg, *args[1:])))
                    for arg in operands(args[0])
                ),
            )
        return node

    def projection(self, node):
        if opcode(node) == "slice":
            mask, start, stop, step = operands(node)
            shape = self.space(mask)
            if (
                shape is not None
                and shape[0] % 2 == shape[1] % 2 == 0
                and (self.affine(stop) == shape)
                and (opcode(start) == opcode(step) == "constant")
                and (literal(start) in (0, 1))
                and (literal(step) == 2)
                and self.total(node)
            ):
                if literal(start):
                    mask = make_value("shr", BITS, (mask, start))
                return (mask, shape)
        if opcode(node) in {"and", "or", "xor", "invert"} and node.type == BITS:
            children = [self.projection(arg) for arg in operands(node)]
            if all(child is not None for child in children):
                shapes = {child[1] for child in children}
                if len(shapes) == 1:
                    mask = make_value(opcode(node), BITS, tuple(child[0] for child in children))
                    return (mask, children[0][1])
        return None


def _degree(node, term):
    if isinstance(node, BlockArgument):
        return int(node == term)
    if opcode(node) in {"constant", "units"}:
        return 0
    if opcode(node) == "width":
        if operands(node)[0].type == TERM or opcode(operands(node)[0]) == "bits":
            return 0
        raise ValueError("width is not fixed by the term space")
    degrees = [_degree(arg, term) for arg in operands(node)]
    if opcode(node) in {"bits", "slice", "bit", "shift", "shl", "shr"}:
        if any(degrees[1:]):
            raise ValueError("term-dependent bit selection")
        return degrees[0]
    if opcode(node) == "with_bits":
        return degrees[1]
    if opcode(node) in {"count", "cast", "neg", "prefix_parity", "invert"}:
        return degrees[0]
    if opcode(node) == "count_stride":
        # A strided popcount sums selected source bits. It is affine in the
        # term when its stride and offset operands do not depend on the term.
        if any(degrees[1:]):
            raise ValueError("term-dependent stride")
        return degrees[0]
    if opcode(node) in {"add", "sub", "xor", "interleave"}:
        return max(degrees)
    if opcode(node) in {"and", "or"}:
        return sum(degrees)
    if opcode(node) == "mul" and node.type in {INT, BOOL}:
        return sum(degrees)
    if (
        opcode(node) == "mod"
        and opcode(operands(node)[1]) == "constant"
        and (literal(operands(node)[1]) == 2)
    ):
        return degrees[0]
    raise ValueError("not affine over binary term bits")


def _key(value):
    if isinstance(value, BlockArgument) or value.owner.regions:
        return value
    return opcode(value), value.type, literal(value), tuple(_key(arg) for arg in operands(value))


def _same(left, right):
    return _key(left) == _key(right)


def _insert_before(block, value, before):
    if not isinstance(value, OpResult) or value.owner.parent is not None:
        return
    for arg in operands(value):
        _insert_before(block, arg, before)
    block.insert_op_before(value.owner, before)


def _prune(value):
    if not isinstance(value, OpResult) or value.uses or value.owner.parent is None:
        return
    op = value.owner
    args = tuple(op.operands)
    op.parent.erase_op(op)
    for arg in args:
        _prune(arg)


def optimize_function(function: FuncOp, *, algebra: ModuleOp) -> FuncOp:
    """
    Fuse proven bit projections and inline total algebra expressions in SSA.
    """
    optimized = function.clone()
    if optimized.attributes.get("propaq.mutated_arguments"):
        return optimized
    facts = _GateFacts(algebra, optimized)
    for operation in reversed(tuple(optimized.walk())):
        if operation.parent is None:
            continue
        if (
            len(operation.results) != 1
            or operation.regions
            or not operation.name.startswith("propaq.")
        ):
            continue
        old = operation.results[0]
        rewritten = facts.inline(old)
        if _same(old, rewritten):
            continue
        _insert_before(operation.parent, rewritten, operation)
        old.replace_all_uses_with(rewritten)
        _prune(old)
    return optimized


def hoist_gate_values(
    function: FuncOp, *, algebra: ModuleOp
) -> tuple[FuncOp, tuple[tuple[str | None, SSAValue], ...]]:
    """
    Cache total gate-only SSA expressions in the generator context.
    """
    rewritten = optimize_function(function, algebra=algebra)
    if rewritten.attributes.get("propaq.mutated_arguments"):
        return rewritten, ()
    facts = _GateFacts(algebra, rewritten)
    originals = dict(zip(rewritten.body.block.args, function.body.block.args))
    values: dict[Any, tuple[Any, Any]] = {}
    names = {value.name_hint for op in rewritten.walk() for value in op.results}
    names.update(
        arg.name_hint
        for op in rewritten.walk()
        for region in op.regions
        for block in region.blocks
        for arg in block.args
    )
    for operation in reversed(tuple(rewritten.walk())):
        if operation.parent is None:
            continue
        if (
            len(operation.results) != 1
            or operation.regions
            or not operation.name.startswith("propaq.")
        ):
            continue
        value = operation.results[0]
        if (
            value.type not in {INT, REAL, BOOL, BITS, TERM}
            or opcode(value) in {"constant", "bits", "units", "width"}
            or not (_variables(value) & {facts.generator, facts.angle})
            or not facts.gate_only(value)
            or not facts.total(value)
        ):
            continue
        key = _key(value)
        if key not in values:
            index = len(values)
            while f"_gate{index}" in names:
                index += 1
            name = f"_gate{index}"
            names.add(name)
            original = _expand(value, {}, originals)
            argument = rewritten.body.block.insert_arg(value.type, len(rewritten.body.block.args))
            argument.name_hint = name
            values[key] = (argument, original)
        argument, _ = values[key]
        value.replace_all_uses_with(argument)
        _prune(value)
    rewritten.update_function_type()
    return rewritten, tuple((arg.name_hint, value) for arg, value in values.values())


def unchanged_predicate(algebra: ModuleOp) -> SSAValue | None:
    """
    Return a proven affine unchanged predicate, otherwise keep a general scan.
    """
    action = next(fn for fn in functions(algebra) if function_name(fn) == "conjugate")
    source = action.body.block.args[0]
    first = next((op for op in action.body.block.ops if op.regions), None)
    if first is None or first.name != "propaq.if":
        return None
    returns = [op for op in first.regions[0].block.ops if op.name == "propaq.return"]
    if len(returns) != 1 or opcode(returns[0].operands[0]) != "promote":
        return None
    if operands(returns[0].operands[0])[0] != source:
        return None
    try:
        predicate = _expand(first.operands[0], {function_name(fn): fn for fn in functions(algebra)})
        if opcode(predicate) not in {"eq", "ne"}:
            return None
        left, right = operands(predicate)
        if opcode(left) == "constant":
            left, right = right, left
        if opcode(right) != "constant" or literal(right) not in (0, 1):
            return None
        parity = (
            opcode(left) == "mod"
            and opcode(operands(left)[1]) == "constant"
            and literal(operands(left)[1]) == 2
            or opcode(left) == "and"
            and any(opcode(arg) == "constant" and literal(arg) == 1 for arg in operands(left))
        )
        if parity and _degree(left, source) <= 1:
            candidate: SSAValue = first.operands[0]
            return candidate
    except (KeyError, ValueError):
        pass
    return None
