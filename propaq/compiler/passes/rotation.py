"""Recognize real two-branch rotations in the operator IR."""

from dataclasses import dataclass

from propaq.compiler.ir import Expr, Function, Kind, Statement
from propaq.compiler.passes.analysis import _expand, _GateFacts, _variables


@dataclass(frozen=True)
class Rotation:
    """The unchanged predicate and real sign of the sine branch."""

    guard: Function
    sign: Function


def _plain(node):
    while node.op == "cast":
        node = node.args[0]
    return node


def _term(node):
    return node.args[0] if node.op == "promote" else None


def _scaled(node):
    factors = []
    while node.op == "mul" and node.kind == Kind.EXPANSION:
        factors.append(_plain(node.args[0]))
        node = node.args[1]
    return factors, _term(node)


def _xor_term(node, source, other):
    if node is None or node.op != "with_bits" or node.args[0] != source:
        return False
    bits = node.args[1]
    expected = {Expr(Kind.BITS, "bits", (source,)), Expr(Kind.BITS, "bits", (other,))}
    return bits.op == "xor" and set(bits.args) == expected


def _sign(node):
    node = _plain(node)
    if node.op == "neg":
        return _sign(node.args[0])
    if node.op == "constant":
        return node.kind in {Kind.INT, Kind.REAL} and node.value in {-1, 1}
    if node.op != "sub" or node.args[0] != Expr(Kind.INT, "constant", value=1):
        return False
    multiplied = node.args[1]
    if multiplied.op != "mul" or multiplied.args[0] != Expr(Kind.INT, "constant", value=2):
        return False
    bit = multiplied.args[1]
    return bit.op == "and" and any(a == Expr(Kind.INT, "constant", value=1) for a in bit.args)


def _real(node):
    node = _plain(node)
    if node.kind in {Kind.REAL, Kind.INT}:
        return True
    if node.op == "constant":
        return node.value[1] == 0
    if node.op == "pow":
        return node.args[0] in (
            Expr(Kind.INT, "constant", value=-1),
            Expr(Kind.INT, "neg", (Expr(Kind.INT, "constant", value=1),)),
        )
    return node.op in {"add", "sub", "mul", "neg"} and all(_real(a) for a in node.args)


def analyze_rotation(algebra):
    """Return a specialization only when its emitted action has the required form."""
    functions = {fn.name: fn for fn in algebra.functions}
    action = functions["conjugate"]
    if len(action.arguments) != 3:
        return None
    source, generator, angle = (
        Expr(kind, "variable", value=name) for name, kind in action.arguments
    )
    facts = _GateFacts(algebra, action)
    try:
        first = action.body[0]
        if (
            first.op != "if"
            or first.otherwise
            or len(first.body) != 1
            or first.body[0].op != "return"
            or _term(first.body[0].value) != source
        ):
            return None
        guard = facts.inline(first.value)
        if angle.value in _variables(guard) or not facts.total(guard):
            return None
        env = {}
        for statement in action.body[1:-1]:
            if statement.op != "assign" or statement.value[0] in dict(action.arguments):
                return None
            name, value = statement.value
            value = facts.inline(_expand(value, functions, env))
            if not facts.total(value):
                return None
            env[name] = value
        returned = action.body[-1]
        if returned.op != "return":
            return None
        value = facts.inline(_expand(returned.value, functions, env))
        if value.op != "add":
            return None
        cosine, retained = _scaled(value.args[0])
        sine, child = _scaled(value.args[1])
        if retained != source or cosine != [Expr(Kind.REAL, "cos", (angle,))]:
            return None
        if not _xor_term(child, source, generator) or len(sine) != 1:
            return None
        coefficient = _plain(sine[0])
        if coefficient.op == "sin":
            sign, trig = Expr(Kind.INT, "constant", value=1), coefficient
        elif coefficient.op == "mul":
            sign, trig = (_plain(arg) for arg in coefficient.args)
            if sign.op == "sin":
                sign, trig = trig, sign
        else:
            return None
        if trig != Expr(Kind.REAL, "sin", (angle,)) or not _sign(sign):
            return None
        if angle.value in _variables(sign) or not facts.total(sign):
            return None

        product = functions["product"]
        if len(product.body) != 1 or product.body[0].op != "return":
            return None
        factors, term = _scaled(_expand(product.body[0].value, functions))
        a, b = (Expr(k, "variable", value=n) for n, k in product.arguments)
        if len(factors) != 1 or not _xor_term(term, a, b):
            return None
        phase = factors[0]
        if phase.op != "pow" or phase.args[0] != Expr(Kind.COMPLEX, "constant", value=(0.0, 1.0)):
            return None
        adjoint = functions["adjoint"]
        if (
            len(adjoint.body) != 1
            or adjoint.body[0].op != "return"
            or _term(adjoint.body[0].value)
            != Expr(Kind.TERM, "variable", value=adjoint.arguments[0][0])
        ):
            return None
        overlap = functions["overlap"]

        def real_returns(body):
            return all(
                (s.op != "return" or _real(_expand(s.value, functions)))
                and real_returns(s.body)
                and real_returns(s.otherwise)
                for s in body
            )

        if not real_returns(overlap.body):
            return None
    except (KeyError, ValueError):
        return None
    arguments = action.arguments[:2]
    return Rotation(
        Function("rotation_unchanged", arguments, Kind.BOOL, (Statement("return", guard),)),
        Function("rotation_sign", arguments, sign.kind, (Statement("return", sign),)),
    )
