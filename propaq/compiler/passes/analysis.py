"""Conservative index-fold proofs and gate partial evaluation."""

from propaq.compiler.ir import Expr, Function, Kind, Statement


def optimize_function(function, *, algebra):
    """Fuse bit projections in ordinary algebra functions and observable queries."""
    facts = _GateFacts(algebra, function)
    assigned = set()

    def body(statements):
        result = []
        for statement in statements:
            value = statement.value
            if statement.op == "assign":
                assigned.add(value[0])
                value = value[0], facts.inline(value[1])
            elif statement.op == "for":
                assigned.add(value[0])
                value = value[0], value[1], tuple(facts.inline(arg) for arg in value[2])
            elif isinstance(value, Expr):
                value = facts.inline(value)
            result.append(
                Statement(statement.op, value, body(statement.body), body(statement.otherwise))
            )
        return tuple(result)

    rewritten = body(function.body)
    if assigned & {name for name, _ in function.arguments}:
        return function
    return Function(function.name, function.arguments, function.result, rewritten)


def hoist_gate_values(function, *, algebra):
    """Lift total gate-only values, proving shapes before moving mask operations."""
    facts = _GateFacts(algebra, function)
    values = {}
    names = {name for name, _ in function.arguments}
    assigned = set()

    def local_names(statements):
        for statement in statements:
            if statement.op in {"assign", "for"}:
                names.add(statement.value[0])
                assigned.add(statement.value[0])
            local_names(statement.body)
            local_names(statement.otherwise)

    local_names(function.body)
    if assigned & {name for name, _ in function.arguments}:
        return function, ()

    def rewrite(node):
        node = facts.inline(node)
        eligible = (
            bool(_variables(node) & {facts.generator, facts.angle})
            and facts.gate_only(node)
            and facts.total(node)
        )
        if (
            node.kind in {Kind.INT, Kind.REAL, Kind.BOOL, Kind.BITS, Kind.TERM}
            and node.op not in {"constant", "variable", "bits", "units", "width"}
            and eligible
        ):
            key = repr(node)
            if key not in values:
                index = len(values)
                while f"_gate{index}" in names:
                    index += 1
                name = f"_gate{index}"
                names.add(name)
                values[key] = (name, node)
            return Expr(node.kind, "variable", value=values[key][0])
        return Expr(node.kind, node.op, tuple(rewrite(arg) for arg in node.args), node.value)

    def body(statements):
        result = []
        for statement in statements:
            value = statement.value
            if statement.op == "assign":
                value = value[0], rewrite(value[1])
            elif statement.op == "for":
                value = value[0], value[1], tuple(rewrite(arg) for arg in value[2])
            elif isinstance(value, Expr):
                value = rewrite(value)
            result.append(
                Statement(statement.op, value, body(statement.body), body(statement.otherwise))
            )
        return tuple(result)

    rewritten = body(function.body)
    lifted = tuple(values.values())
    arguments = function.arguments + tuple((name, value.kind) for name, value in lifted)
    return Function(function.name, arguments, function.result, rewritten), lifted


def _expand(node, functions, bindings=None):
    bindings = bindings or {}
    if node.op == "variable":
        return bindings.get(node.value, node)
    args = tuple(_expand(arg, functions, bindings) for arg in node.args)
    if node.op == "call":
        function = functions[node.value]
        if not function.body or function.body[-1].op != "return":
            raise ValueError("not a straight-line expression")
        used = _variables(function.body[-1].value)
        for statement in reversed(function.body[:-1]):
            if statement.op != "assign" or statement.value[0] not in used:
                raise ValueError("cannot discard an assignment during inlining")
            name, value = statement.value
            used.remove(name)
            used.update(_variables(value))
        if any(name not in used for name, _ in function.arguments):
            raise ValueError("cannot discard an argument during inlining")
        env = dict(zip((name for name, _ in function.arguments), args))
        for statement in function.body:
            if statement.op == "assign":
                name, value = statement.value
                env[name] = _expand(value, functions, env)
            elif statement.op == "return":
                return _expand(statement.value, functions, env)
            else:
                raise ValueError("not a straight-line expression")
        raise ValueError("missing return")
    return Expr(node.kind, node.op, args, node.value)


def _variables(node):
    names = {node.value} if node.op == "variable" else set()
    for arg in node.args:
        names.update(_variables(arg))
    return names


class _GateFacts:
    def __init__(self, algebra, function):
        self.functions = {fn.name: fn for fn in algebra.functions}
        self.source = function.arguments[0][0]
        self.terms = {name for name, kind in function.arguments if kind == Kind.TERM}
        self.generator = next(
            (name for name, kind in function.arguments[1:] if kind == Kind.TERM), self.source
        )
        self.angle = next((name for name, kind in function.arguments if kind == Kind.REAL), None)
        self.bits = algebra.bits_per_unit
        self.units = max(1, 4096 // self.bits)

    def affine(self, node):
        if node.op == "constant" and node.kind == Kind.INT:
            return 0, node.value
        if (
            node.op == "units"
            and node.args[0].op == "variable"
            and node.args[0].value in self.terms
        ):
            return 1, 0
        if node.op in {"add", "sub", "mul"}:
            a, b = (self.affine(arg) for arg in node.args)
            if a is None or b is None:
                return None
            if node.op == "add":
                return a[0] + b[0], a[1] + b[1]
            if node.op == "sub":
                return a[0] - b[0], a[1] - b[1]
            if a[0] == 0:
                return a[1] * b[0], a[1] * b[1]
            if b[0] == 0:
                return b[1] * a[0], b[1] * a[1]
        return None

    def space(self, node):
        if node.op == "bits" and node.args[0].op == "variable" and node.args[0].value in self.terms:
            return self.bits, 0
        if node.op in {"invert", "prefix_parity", "shl", "shr"}:
            return self.space(node.args[0])
        if node.op == "mask":
            return self.affine(node.args[1])
        if node.op in {"and", "or", "xor", "interleave"}:
            a, b = (self.space(arg) for arg in node.args)
            if a is not None and a == b:
                return (2 * a[0], 2 * a[1]) if node.op == "interleave" else a
        if node.op == "slice":
            source = self.space(node.args[0])
            start, stop, step = node.args[1:]
            if (
                source is not None
                and start.op == step.op == "constant"
                and step.value > 0
                and self.affine(stop) == source
                and source[0] % step.value == 0
                and 0 <= start.value <= source[0] + source[1]
            ):
                return source[0] // step.value, -((start.value - source[1]) // step.value)
        return None

    def bounds(self, node):
        affine = self.affine(node)
        if affine is not None:
            a, b = affine
            low, high = sorted((a + b, a * self.units + b))
            return (low, high) if -(1 << 63) <= low <= high < 1 << 63 else None
        if node.op in {"count", "count_stride"}:
            shape = self.space(node.args[0])
            if shape is not None:
                return 0, max(shape[0] + shape[1], shape[0] * self.units + shape[1])
        if node.op == "cast" and node.args[0].kind == Kind.INT:
            return self.bounds(node.args[0])
        if node.op in {"add", "sub", "mul", "mod", "floordiv", "shr", "shl", "and", "or", "xor"}:
            a, b = (self.bounds(arg) for arg in node.args)
            if a is None or b is None:
                return None
            if node.op == "add":
                result = a[0] + b[0], a[1] + b[1]
            elif node.op == "sub":
                result = a[0] - b[1], a[1] - b[0]
            elif node.op == "mul":
                products = [x * y for x in a for y in b]
                result = min(products), max(products)
            elif node.op in {"mod", "floordiv"} and b[0] == b[1] and b[0] > 0:
                result = (0, b[0] - 1) if node.op == "mod" else (a[0] // b[0], a[1] // b[0])
            elif node.op in {"shr", "shl"} and b[0] == b[1] and 0 <= b[0] < 64:
                result = (
                    (a[0] >> b[0], a[1] >> b[0])
                    if node.op == "shr"
                    else (-(1 << 63), (1 << 63) - 1)
                )
            elif node.op == "and" and b[0] == b[1] and b[0] >= 0:
                result = 0, b[0]
            elif node.op in {"and", "or", "xor"}:
                result = -(1 << 63), (1 << 63) - 1
            else:
                return None
            if -(1 << 63) <= result[0] <= result[1] < 1 << 63:
                return result
        return None

    def total(self, node):
        if node.op == "constant":
            return True
        if node.op == "variable":
            return node.value in self.terms | {self.angle}
        if not all(self.total(arg) for arg in node.args):
            return False
        if node.op in {"bits", "units"}:
            return node.args[0].op == "variable" and node.args[0].value in self.terms
        if node.op == "width":
            return self.space(node.args[0]) is not None
        if node.kind == Kind.BITS:
            shape = self.space(node)
            if shape is None:
                return False
            if node.op == "mask":
                bound = self.bounds(node.args[0])
                minimum = min(shape[0] + shape[1], shape[0] * self.units + shape[1])
                return (
                    bound is not None
                    and bound[0] >= 0
                    and bound[1].bit_length() <= minimum
                    and shape[0] >= 0
                    and shape[1] <= self.bits - shape[0]
                    and shape[0] <= self.bits
                )
            if node.op in {"shl", "shr"}:
                count = self.bounds(node.args[1])
                return count is not None and count[0] >= 0
            if node.op == "interleave":
                return shape[0] <= self.bits and shape[1] <= self.bits - shape[0]
            return node.op in {"and", "or", "xor", "slice", "invert", "prefix_parity"}
        if node.op == "with_bits":
            return (
                node.args[0].op == "variable"
                and node.args[0].value in self.terms
                and self.space(node.args[1]) == (self.bits, 0)
            )
        if node.kind == Kind.INT:
            return self.bounds(node) is not None
        if node.kind == Kind.BOOL:
            return node.op in {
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
        return node.op in {
            "cast",
            "neg",
            "add",
            "sub",
            "mul",
            "div",
            "sin",
            "cos",
            "sqrt",
        } and node.kind in {Kind.REAL, Kind.COMPLEX}

    def gate_only(self, node):
        if node.op == "variable":
            return node.value in {self.generator, self.angle}
        if node.op in {"units", "width"}:
            return self.total(node)
        if node.op == "with_bits":
            return self.total(node) and self.gate_only(node.args[1])
        return all(self.gate_only(arg) for arg in node.args)

    def inline(self, node):
        args = tuple(self.inline(arg) for arg in node.args)
        node = Expr(node.kind, node.op, args, node.value)
        call = node
        if node.op in {"product", "adjoint"} and all(
            arg.op == "promote" and arg.args[0].kind == Kind.TERM for arg in args
        ):
            call = Expr(node.kind, "call", tuple(arg.args[0] for arg in args), node.op)
        if call.op == "call":
            try:
                return self.inline(_expand(call, self.functions))
            except (KeyError, ValueError):
                return node
        if node.op == "bits" and args[0].op == "with_bits" and self.total(args[0]):
            return args[0].args[1]
        if node.op == "units" and self.total(node):
            return Expr(Kind.INT, "units", (Expr(Kind.TERM, "variable", value=self.generator),))
        if node.op == "width" and self.total(node):
            a, b = self.space(args[0])
            units = Expr(Kind.INT, "units", (Expr(Kind.TERM, "variable", value=self.generator),))
            value = Expr(Kind.INT, "mul", (units, Expr(Kind.INT, "constant", value=a)))
            return (
                Expr(Kind.INT, "add", (value, Expr(Kind.INT, "constant", value=b))) if b else value
            )
        if node.op in {"count", "any"} and args[0].kind == Kind.BITS:
            projection = self.projection(args[0])
            if projection is not None:
                mask, _ = projection
                return Expr(
                    node.kind,
                    "count_stride" if node.op == "count" else "any_stride",
                    (
                        mask,
                        Expr(Kind.INT, "constant", value=0),
                        Expr(Kind.INT, "constant", value=2),
                    ),
                )
        if node.op == "slice" and args[0].op == "xor" and self.total(node):
            return Expr(
                Kind.BITS,
                "xor",
                tuple(
                    self.inline(Expr(Kind.BITS, "slice", (arg, *args[1:]))) for arg in args[0].args
                ),
            )
        return node

    def projection(self, node):
        if node.op == "slice":
            mask, start, stop, step = node.args
            shape = self.space(mask)
            if (
                shape is not None
                and shape[0] % 2 == shape[1] % 2 == 0
                and self.affine(stop) == shape
                and start.op == step.op == "constant"
                and start.value in (0, 1)
                and step.value == 2
                and self.total(node)
            ):
                if start.value:
                    mask = Expr(Kind.BITS, "shr", (mask, start))
                return mask, shape
        if node.op in {"and", "or", "xor", "invert"} and node.kind == Kind.BITS:
            children = [self.projection(arg) for arg in node.args]
            if all(child is not None for child in children):
                shapes = {child[1] for child in children}
                if len(shapes) == 1:
                    mask = Expr(Kind.BITS, node.op, tuple(child[0] for child in children))
                    return mask, children[0][1]
        return None


def _degree(node, term):
    if node.op == "variable":
        return int(node.value == term)
    if node.op in {"constant", "units"}:
        return 0
    if node.op == "width":
        if node.args[0].kind == Kind.TERM or node.args[0].op == "bits":
            return 0
        raise ValueError("width is not fixed by the term space")
    degrees = [_degree(arg, term) for arg in node.args]
    if node.op in {"bits", "slice", "bit", "shift", "shl", "shr"}:
        if any(degrees[1:]):
            raise ValueError("term-dependent bit selection")
        return degrees[0]
    if node.op == "with_bits":
        return degrees[1]
    if node.op in {"count", "cast", "neg", "prefix_parity", "invert"}:
        return degrees[0]
    if node.op in {"add", "sub", "xor", "interleave"}:
        return max(degrees)
    if node.op in {"and", "or"}:
        return sum(degrees)
    if node.op == "mul" and node.kind in {Kind.INT, Kind.BOOL}:
        return sum(degrees)
    if node.op == "mod" and node.args[1].op == "constant" and node.args[1].value == 2:
        return degrees[0]
    raise ValueError("not affine over binary term bits")


def unchanged_fold(algebra):
    """Return an affine unchanged predicate, or None without a proof."""
    functions = {function.name: function for function in algebra.functions}
    action = functions["conjugate"]
    term = action.arguments[0][0]
    first = action.body[0]
    if first.op != "if" or len(first.body) != 1:
        return None
    returned = first.body[0]
    if returned.op != "return" or returned.value.op != "promote":
        return None
    value = returned.value.args[0]
    if value.op != "variable" or value.value != term or value.kind != Kind.TERM:
        return None
    try:
        predicate = _expand(first.value, functions)
        if predicate.op not in {"eq", "ne"}:
            return None
        left, right = predicate.args
        if left.op == "constant":
            left, right = right, left
        if right.op != "constant" or right.value not in (0, 1):
            return None
        parity = (
            left.op == "mod"
            and left.args[1].op == "constant"
            and left.args[1].value == 2
            or left.op == "and"
            and any(arg.op == "constant" and arg.value == 1 for arg in left.args)
        )
        if parity and _degree(left, term) <= 1:
            return first.value
    except (KeyError, ValueError):
        pass
    return None
