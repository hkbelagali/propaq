"""
Prove conservative storage and weight bounds from xDSL.
"""

from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import OpResult

from propaq.compiler.dialects import (
    INT,
    bits_per_unit,
    function_name,
    functions,
    literal,
    opcode,
    operands,
)
from propaq.compiler.passes.analysis import _expand


def positions_per_weight(algebra: ModuleOp) -> int | None:
    """
    Return a proven position/weight ratio, or leave storage adaptive.
    """
    definitions = {function_name(fn): fn for fn in functions(algebra)}
    weight = definitions["weight"]
    block = weight.body.block
    returns = [op for op in block.ops if op.name == "propaq.return"]
    if len(returns) != 1 or any(op.regions for op in block.ops):
        return None
    try:
        value = _expand(returns[0].operands[0], definitions)
    except (KeyError, ValueError):
        return None
    source = block.args[0]
    if opcode(value) != "count":
        return None
    mask = operands(value)[0]
    if opcode(mask) == "bits" and operands(mask)[0] == source:
        return 1
    if bits_per_unit(algebra) % 2 or opcode(mask) != "or":
        return None
    projections = set()
    for projection in operands(mask):
        if opcode(projection) != "slice":
            return None
        bits, start, stop, step = operands(projection)
        if opcode(bits) != "bits" or operands(bits)[0] != source:
            return None
        if opcode(start) != "constant" or opcode(step) != "constant" or literal(step) != 2:
            return None
        if (
            opcode(stop) != "width"
            or opcode(operands(stop)[0]) != "bits"
            or operands(operands(stop)[0])[0] != source
        ):
            return None
        projections.add(literal(start))
    return 2 if projections == {0, 1} else None


def weight_bounded_by_units(algebra: ModuleOp) -> bool:
    """
    Return whether each weight is provably between 0 and `n_units`.
    """
    definitions = {function_name(fn): fn for fn in functions(algebra)}
    function = definitions.get("weight")
    if function is None:
        return False
    arguments = function.body.block.args
    if len(arguments) != 1:
        return False
    try:
        _expand_returns(algebra, function, definitions, arguments[0])
    except (KeyError, ValueError):
        return False
    return True


def _expand_returns(algebra, function, definitions, source):
    from propaq.compiler.passes.analysis import _GateFacts

    returns = []

    def visit(block):
        for operation in block.ops:
            if operation.name == "propaq.return":
                returns.append(operation.values[0])
            elif operation.name == "propaq.if":
                visit(operation.then_region.block)
                visit(operation.else_region.block)
            elif operation.name == "propaq.loop":
                if _contains_return(operation.body.block):
                    raise ValueError("weight loop contains an early return")

    visit(function.body.block)
    if not returns:
        raise ValueError("weight function has no return")
    facts = _GateFacts(algebra, function)
    # The fact analyzer needs only the functions and argument types. Keep the
    # source argument explicit so the interval proof cannot use basis names.
    facts.terms = {source}
    for value in returns:
        if not _bounded_weight_value(value, definitions, source, facts):
            raise ValueError("weight result is not proved to fit n_units")


def _contains_return(block):
    for operation in block.ops:
        if operation.name == "propaq.return":
            return True
        if operation.name == "propaq.if" and any(
            _contains_return(region.block)
            for region in (operation.then_region, operation.else_region)
        ):
            return True
        if operation.name == "propaq.loop" and _contains_return(operation.body.block):
            return True
    return False


def _bounded_weight_value(value, definitions, source, facts):
    if opcode(value) == "constant" and value.type == INT:
        return literal(value) in {0, 1}
    if isinstance(value, OpResult):
        owner = value.owner
        if owner.name == "propaq.if":
            index = value.index
            for region in (owner.then_region, owner.else_region):
                terminator = region.block.last_op
                if terminator is None or terminator.name != "propaq.yield":
                    return False
                if not _bounded_weight_value(terminator.values[index], definitions, source, facts):
                    return False
            return True
        if owner.name == "propaq.loop":
            return _bounded_weight_loop(value, definitions, source, facts)
    if opcode(value) in {"count", "count_stride"}:
        shape = _weight_space(operands(value)[0], definitions, facts)
        if shape is None:
            return False
        coefficient, offset = shape
        return coefficient <= 1 and coefficient + offset <= 1 and offset >= 0
    if opcode(value) != "call":
        return False
    try:
        expanded = _expand(value, definitions)
    except (KeyError, ValueError):
        return False
    return expanded is not value and _bounded_weight_value(expanded, definitions, source, facts)


def _weight_space(value, definitions, facts):
    if isinstance(value, OpResult) and value.owner.name == "propaq.if":
        index = value.index
        shapes = []
        for region in (value.owner.then_region, value.owner.else_region):
            terminator = region.block.last_op
            if terminator is None or terminator.name != "propaq.yield":
                return None
            shapes.append(_weight_space(terminator.values[index], definitions, facts))
        return shapes[0] if shapes[0] is not None and shapes[0] == shapes[1] else None

    op = opcode(value)
    args = operands(value)
    if op == "bits":
        return facts.space(value)
    if op in {"invert", "prefix_parity", "shl", "shr"}:
        return _weight_space(args[0], definitions, facts)
    if op == "mask":
        return facts.affine(args[1])
    if op in {"and", "or", "xor", "interleave"}:
        left = _weight_space(args[0], definitions, facts)
        right = _weight_space(args[1], definitions, facts)
        if left is not None and left == right:
            return (2 * left[0], 2 * left[1]) if op == "interleave" else left
        return None
    if op == "slice":
        source = _weight_space(args[0], definitions, facts)
        start, stop, step = args[1:]
        if (
            source is None
            or opcode(start) != "constant"
            or opcode(step) != "constant"
            or literal(step) <= 0
        ):
            return None
        stop_shape = facts.affine(stop)
        if opcode(stop) == "width":
            stop_shape = _weight_space(operands(stop)[0], definitions, facts)
        if (
            stop_shape != source
            or source[0] % literal(step) != 0
            or not 0 <= literal(start) <= source[0] + source[1]
        ):
            return None
        return (
            source[0] // literal(step),
            -((literal(start) - source[1]) // literal(step)),
        )
    if op == "call":
        try:
            expanded = _expand(value, definitions)
        except (KeyError, ValueError):
            return None
        if expanded is not value:
            return _weight_space(expanded, definitions, facts)
    return facts.space(value)


def _bounded_weight_loop(value, definitions, source, facts):
    loop = value.owner
    if value.index != 0 or loop.kind.data != "range" or loop.n_bounds.value.data != 2:
        return False
    start, stop, initial = tuple(loop.operands)
    if opcode(start) != "constant" or literal(start) != 0:
        return False
    if opcode(stop) != "units" or operands(stop)[0] != source:
        return False
    if opcode(initial) != "constant" or literal(initial) != 0:
        return False
    if len(loop.results) != 1 or loop.results[0].type != INT:
        return False
    carry = loop.body.block.args[1]
    terminator = loop.body.block.last_op
    if terminator is None or terminator.name != "propaq.yield" or len(terminator.values) != 1:
        return False
    return _weight_loop_step(terminator.values[0], carry, definitions)


def _weight_loop_step(value, carry, definitions):
    if value is carry:
        return True
    if isinstance(value, OpResult):
        owner = value.owner
        if owner.name == "propaq.if":
            index = value.index
            return all(
                region.block.last_op is not None
                and region.block.last_op.name == "propaq.yield"
                and _weight_loop_step(region.block.last_op.values[index], carry, definitions)
                for region in (owner.then_region, owner.else_region)
            )
    try:
        expanded = _expand(value, definitions)
    except (KeyError, ValueError):
        return False
    if opcode(expanded) != "add":
        return False
    left, right = operands(expanded)
    return (left is carry and _constant_zero_or_one(right)) or (
        right is carry and _constant_zero_or_one(left)
    )


def _constant_zero_or_one(value):
    return opcode(value) == "constant" and value.type == INT and literal(value) in {0, 1}
