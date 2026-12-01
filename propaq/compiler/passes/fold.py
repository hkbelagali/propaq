"""Construct index masks by transposing proven binary linear expressions."""

from propaq.compiler.passes.analysis import _degree, _expand, _GateFacts, _variables


class _LinearMask:
    def __init__(self, algebra, action, emit):
        self.facts = _GateFacts(algebra, action)
        self.emit = emit
        self.zero = f"Mask::<W>::new([0; W], n * {algebra.bits_per_unit})"

    def independent(self, node):
        return self.facts.source not in _variables(node)

    def mask(self, node, pattern):
        shape = self.facts.space(node)
        if shape is None or min(shape) < 0:
            raise ValueError("mask width is not a nonnegative affine expression")
        a, b = shape
        return f"Mask::<W>::new([{pattern}; W], n * {a} + {b})"

    def scalar(self, node):
        if self.independent(node):
            return self.zero
        if node.op == "count":
            return self.pull(node.args[0], self.mask(node.args[0], "u64::MAX"))
        if node.op == "count_stride" and tuple(arg.value for arg in node.args[1:]) == (0, 2):
            return self.pull(node.args[0], self.mask(node.args[0], "0x5555_5555_5555_5555u64"))
        if node.op in {"cast", "neg"}:
            return self.scalar(node.args[0])
        if node.op == "mod" and node.args[1].op == "constant" and node.args[1].value == 2:
            return self.scalar(node.args[0])
        if node.op in {"add", "sub", "xor"}:
            return f"({self.scalar(node.args[0])}).xor({self.scalar(node.args[1])})"
        if node.op in {"mul", "and", "or"}:
            a, b = node.args
            if self.independent(a):
                a, b = b, a
            if self.independent(b):
                parity = 0 if node.op == "or" else 1
                return f"if ({self.emit(b)}) & 1 == {parity} {{ {self.scalar(a)} }} else {{ {self.zero} }}"
        raise ValueError("unsupported scalar transpose")

    def pull(self, node, cotangent):
        if self.independent(node):
            return self.zero
        if (
            node.op == "bits"
            and node.args[0].op == "variable"
            and node.args[0].value == self.facts.source
        ):
            return cotangent
        if node.op == "xor":
            return (
                f"({self.pull(node.args[0], cotangent)}).xor({self.pull(node.args[1], cotangent)})"
            )
        if node.op == "invert":
            return self.pull(node.args[0], cotangent)
        if node.op in {"and", "or"}:
            a, b = node.args
            if self.independent(a):
                a, b = b, a
            if self.independent(b):
                weight = self.emit(b)
                if node.op == "or":
                    weight = f"({weight}).invert()"
                return self.pull(a, f"({cotangent}).and({weight})")
        if node.op in {"shl", "shr"} and self.independent(node.args[1]):
            weight = (
                f"({cotangent}).shift({self.emit(node.args[1])}, {str(node.op == 'shr').lower()})"
            )
            return self.pull(node.args[0], weight)
        if node.op == "prefix_parity":
            weight = f"{{ let c = {cotangent}; let p = c.prefix_parity().xor(c); if c.count() & 1 == 1 {{ p.invert() }} else {{ p }} }}"
            return self.pull(node.args[0], weight)
        if node.op == "slice":
            mask, start, stop, step = node.args
            shape = self.facts.space(mask)
            if (
                shape is not None
                and min(shape) >= 0
                and shape[0] % 2 == shape[1] % 2 == 0
                and self.facts.affine(stop) == shape
                and start.op == step.op == "constant"
                and start.value in (0, 1)
                and step.value == 2
            ):
                weight = f"{{ let c = {cotangent}; c.interleave(Mask::<W>::new([0; W], c.n_bits)).shift({start.value}, true) }}"
                return self.pull(mask, weight)
        raise ValueError("unsupported bitmask transpose")


def linear_mask(algebra, predicate, emit):
    """Emit a closed-form mask when every operation has a proven transpose."""
    action = next(fn for fn in algebra.functions if fn.name == "conjugate")
    builder = _LinearMask(algebra, action, emit)
    try:
        predicate = _expand(predicate, builder.facts.functions)
        if predicate.op not in {"eq", "ne"}:
            return None
        left, right = predicate.args
        if left.op == "constant":
            left, right = right, left
        if right.op != "constant" or right.value not in (0, 1):
            return None
        if _degree(left, builder.facts.source) > 1:
            return None
        predicate = builder.facts.inline(predicate)
        if not builder.facts.total(predicate):
            return None
        left, right = predicate.args
        if left.op == "constant":
            left = right
        return builder.scalar(left)
    except (KeyError, ValueError):
        return None
