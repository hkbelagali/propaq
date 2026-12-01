"""Prove conservative bounds on stored key positions."""

from propaq.compiler.ir import Expr, Kind
from propaq.compiler.passes.analysis import _expand


def positions_per_weight(algebra):
    """Return a proven position/weight ratio, or leave storage adaptive."""
    functions = {fn.name: fn for fn in algebra.functions}
    weight = functions["weight"]
    if len(weight.body) != 1 or weight.body[0].op != "return":
        return None
    try:
        value = _expand(weight.body[0].value, functions)
    except (KeyError, ValueError):
        return None
    source = Expr(Kind.TERM, "variable", value=weight.arguments[0][0])
    bits = Expr(Kind.BITS, "bits", (source,))
    if value.op != "count":
        return None
    mask = value.args[0]
    if mask == bits:
        return 1
    if algebra.bits_per_unit % 2 or mask.op != "or":
        return None
    projections = set()
    for projection in mask.args:
        if projection.op != "slice" or projection.args[0] != bits:
            return None
        _, start, stop, step = projection.args
        if (start.op, step.op) != ("constant", "constant") or step.value != 2:
            return None
        if stop != Expr(Kind.INT, "width", (bits,)):
            return None
        projections.add(start.value)
    return 2 if projections == {0, 1} else None
