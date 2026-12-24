"""
Recognize real two-branch rotations in verified xDSL algebra.
"""

from dataclasses import dataclass

from xdsl.dialects.builtin import ModuleOp
from xdsl.dialects.func import FuncOp
from xdsl.ir import Block

from propaq.compiler.dialects import (
    EXPANSION,
    INT,
    REAL,
    emit_value,
    function_name,
    functions,
    literal,
    make_function,
    make_return,
    make_value,
    opcode,
    operands,
)
from propaq.compiler.passes.analysis import _expand, _GateFacts, _same, _variables


@dataclass(frozen=True)
class Rotation:
    """
    Proven unchanged predicate and real sine-branch sign as SSA functions.
    """

    guard: FuncOp
    sign: FuncOp


def _plain(value):
    while opcode(value) == "cast":
        value = operands(value)[0]
    return value


def _term(value):
    return operands(value)[0] if opcode(value) == "promote" else None


def _scaled(value):
    factors = []
    while opcode(value) == "mul" and value.type == EXPANSION:
        factors.append(_plain(operands(value)[0]))
        value = operands(value)[1]
    return factors, _term(value)


def _xor_term(value, source, other):
    if value is None or opcode(value) != "with_bits" or operands(value)[0] != source:
        return False
    bits = operands(value)[1]
    if opcode(bits) != "xor":
        return False
    left, right = operands(bits)
    return opcode(left) == opcode(right) == "bits" and {operands(left)[0], operands(right)[0]} == {
        source,
        other,
    }


def _constant(value, number):
    return opcode(value) == "constant" and literal(value) == number


def _sign(value):
    value = _plain(value)
    if opcode(value) == "neg":
        return _sign(operands(value)[0])
    if opcode(value) == "constant":
        return value.type in {INT, REAL} and literal(value) in {-1, 1}
    if opcode(value) != "sub" or not _constant(operands(value)[0], 1):
        return False
    multiplied = operands(value)[1]
    if opcode(multiplied) != "mul" or not _constant(operands(multiplied)[0], 2):
        return False
    bit = operands(multiplied)[1]
    return opcode(bit) == "and" and any(_constant(arg, 1) for arg in operands(bit))


def _real(value):
    value = _plain(value)
    if value.type in {REAL, INT}:
        return True
    if opcode(value) == "constant":
        return literal(value)[1] == 0
    if opcode(value) == "pow":
        root = operands(value)[0]
        return _constant(root, -1) or opcode(root) == "neg" and _constant(operands(root)[0], 1)
    return opcode(value) in {"add", "sub", "mul", "neg"} and all(
        _real(arg) for arg in operands(value)
    )


def _return(function):
    block = function.body.block
    if any(op.regions for op in block.ops):
        raise ValueError("not a straight-line return")
    returns = [op for op in block.ops if op.name == "propaq.return"]
    if len(returns) != 1:
        raise ValueError("missing return")
    return returns[0].operands[0]


def _function(name, arguments, value):
    block = Block(arg_types=[arg.type for arg in arguments])
    result = _expand(value, {}, dict(zip(arguments, block.args)))
    emit_value(block, result)
    block.add_op(make_return([result]))
    return make_function(
        name,
        [arg.name_hint for arg in arguments],
        [arg.type for arg in arguments],
        value.type,
        block,
    )


def analyze_rotation(algebra: ModuleOp) -> Rotation | None:
    """
    Select a rotation kernel only for the proven Hermitian binary XOR form.
    """
    definitions = {function_name(fn): fn for fn in functions(algebra)}
    action = definitions["conjugate"]
    if len(action.body.block.args) != 3 or action.attributes.get("propaq.mutated_arguments"):
        return None
    source, generator, angle = action.body.block.args
    facts = _GateFacts(algebra, action)
    try:
        controls = [op for op in action.body.block.ops if op.regions or op.name == "propaq.return"]
        if (
            len(controls) != 2
            or controls[0].name != "propaq.if"
            or controls[-1].name != "propaq.return"
        ):
            return None
        branch = controls[0]
        yes = [op for op in branch.regions[0].block.ops if op.name == "propaq.return"]
        if len(yes) != 1 or _term(yes[0].operands[0]) != source:
            return None
        if any(op.name != "propaq.yield" for op in branch.regions[1].block.ops):
            return None
        guard = facts.inline(branch.operands[0])
        if angle in _variables(guard) or not facts.total(guard):
            return None
        value = facts.inline(_expand(controls[-1].operands[0], definitions))
        if opcode(value) != "add":
            return None
        cosine, retained = _scaled(operands(value)[0])
        sine, child = _scaled(operands(value)[1])
        if (
            retained != source
            or len(cosine) != 1
            or not _same(cosine[0], make_value("cos", REAL, (angle,)))
        ):
            return None
        if not _xor_term(child, source, generator) or len(sine) != 1:
            return None
        coefficient = _plain(sine[0])
        if opcode(coefficient) == "sin":
            sign, trig = make_value("constant", INT, value=1), coefficient
        elif opcode(coefficient) == "mul":
            sign, trig = map(_plain, operands(coefficient))
            if opcode(sign) == "sin":
                sign, trig = trig, sign
        else:
            return None
        if not _same(trig, make_value("sin", REAL, (angle,))) or not _sign(sign):
            return None
        if angle in _variables(sign) or not facts.total(sign):
            return None
        product = definitions["product"]
        factors, term = _scaled(_expand(_return(product), definitions))
        a, b = product.body.block.args
        if len(factors) != 1 or not _xor_term(term, a, b):
            return None
        phase = factors[0]
        if opcode(phase) != "pow" or not _constant(operands(phase)[0], (0.0, 1.0)):
            return None
        adjoint = definitions["adjoint"]
        if _term(_return(adjoint)) != adjoint.body.block.args[0]:
            return None
        for op in definitions["overlap"].walk():
            if op.name == "propaq.return" and not _real(_expand(op.operands[0], definitions)):
                return None
    except (KeyError, ValueError):
        return None
    return Rotation(
        _function("rotation_unchanged", (source, generator), guard),
        _function("rotation_sign", (source, generator), sign),
    )
