"""Lower ordinary basis methods to typed algebra IR."""

import ast
import inspect
import math
import textwrap

from .ir import Algebra, Expr, Function, Kind, Statement


class BasisCompileError(TypeError):
    """A basis method cannot be compiled."""


SCALARS = {Kind.INT, Kind.REAL, Kind.COMPLEX, Kind.BOOL}
RETURNS = {
    "product": Kind.EXPANSION,
    "adjoint": Kind.EXPANSION,
    "conjugate": Kind.EXPANSION,
    "noise": Kind.EXPANSION,
    "weight": Kind.INT,
    "overlap": Kind.COMPLEX,
    "commutes": Kind.BOOL,
    "keep": Kind.BOOL,
    "noise_key": Kind.INT,
}


class _Frontend:
    def __init__(self, basis):
        """Collect typed functions for one basis."""
        self.basis = basis
        self.functions = {}
        self.active = set()
        self.current = ""
        self.source_line = 0
        self.globals = {}

    def _error(self, node, message):
        line = self.source_line + getattr(node, "lineno", 1) - 1
        raise BasisCompileError(f"{self.basis.__name__}.{self.current}:{line}: {message}")

    def _method(self, name, arguments):
        if name in self.functions:
            fn = self.functions[name]
            if tuple(k for _, k in fn.arguments) != tuple(arguments):
                raise BasisCompileError(f"inconsistent argument types for {name}")
            return fn
        if name in self.active:
            raise BasisCompileError(f"recursive basis method {name} is unsupported")
        member = inspect.getattr_static(self.basis, name)
        fn = member.fget if isinstance(member, property) else member
        try:
            lines, first = inspect.getsourcelines(fn)
        except (OSError, TypeError) as exc:
            raise BasisCompileError(f"cannot read source for {self.basis.__name__}.{name}") from exc
        node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if not isinstance(node, ast.FunctionDef):
            raise BasisCompileError(f"{name} must be an ordinary function")
        names = [arg.arg for arg in node.args.args]
        if len(names) != len(arguments) or node.args.vararg or node.args.kwarg:
            raise BasisCompileError(f"wrong signature for {self.basis.__name__}.{name}")
        previous = self.current, self.source_line, self.globals
        self.current, self.source_line = name, first
        self.globals = fn.__globals__
        self.active.add(name)
        try:
            env = dict(zip(names, arguments))
            body, result = self._block(node.body, env, RETURNS.get(name))
            if result is None or not self._returns(body):
                self._error(node, "every path must return a value")
            function = Function(name, tuple(zip(names, arguments)), result, tuple(body))
            self.functions[name] = function
            return function
        finally:
            self.active.remove(name)
            self.current, self.source_line, self.globals = previous

    @staticmethod
    def _returns(body):
        return bool(body) and (
            body[-1].op == "return"
            or body[-1].op == "if"
            and _Frontend._returns(body[-1].body)
            and _Frontend._returns(body[-1].otherwise)
        )

    def _coerce(self, expression, target, node):
        if expression.kind == target:
            return expression
        if target == Kind.BOOL:
            self._error(node, "conditions must be boolean; use .any() for a bitmask")
        if target == Kind.EXPANSION and expression.kind in SCALARS | {Kind.TERM}:
            if expression.kind != Kind.TERM and not (
                expression.op == "constant" and expression.value == 0
            ):
                self._error(
                    node, "a scalar alone is not an operator expansion; multiply it by a term"
                )
            return Expr(target, "promote", (expression,))
        if target in SCALARS and expression.kind in SCALARS:
            if expression.kind == Kind.COMPLEX and target != Kind.COMPLEX:
                self._error(node, "cannot implicitly discard a complex component")
            if target == Kind.INT and expression.kind not in {Kind.INT, Kind.BOOL}:
                self._error(node, "cannot implicitly narrow a scalar to an integer")
            if target == Kind.BOOL and expression.kind != Kind.BOOL:
                self._error(node, "conditions must be boolean")
            return Expr(target, "cast", (expression,))
        self._error(node, f"expected {target}, got {expression.kind}")

    def _block(self, nodes, env, result):
        body = []
        for node in nodes:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, ast.Return):
                value = self._expression(node.value, env)
                result = result or value.kind
                body.append(Statement("return", self._coerce(value, result, node)))
                break
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                value = self._expression(node.value, env)
                if name in env:
                    value = self._coerce(value, env[name], node)
                else:
                    env[name] = value.kind
                body.append(Statement("assign", (name, value)))
            elif isinstance(node, ast.If):
                condition = self._coerce(self._expression(node.test, env), Kind.BOOL, node)
                yes_env, no_env = dict(env), dict(env)
                yes, yes_type = self._block(node.body, yes_env, result)
                no, no_type = self._block(node.orelse, no_env, result or yes_type)
                result = result or yes_type or no_type
                continuing = (
                    no_env
                    if self._returns(yes)
                    else yes_env
                    if self._returns(no)
                    else {k: yes_env[k] for k in yes_env.keys() & no_env.keys()}
                )
                for name in continuing.keys() - env.keys():
                    if name in yes_env and name in no_env and yes_env[name] != no_env[name]:
                        self._error(node, f"branches give {name} different types")
                    env[name] = continuing[name]
                body.append(Statement("if", condition, tuple(yes), tuple(no)))
            elif (
                isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse
            ):
                iterator = node.iter
                if (
                    isinstance(iterator, ast.Call)
                    and isinstance(iterator.func, ast.Name)
                    and iterator.func.id == "range"
                ):
                    args = [
                        self._coerce(self._expression(a, env), Kind.INT, node)
                        for a in iterator.args
                    ]
                    if len(args) == 1:
                        args.insert(0, Expr(Kind.INT, "constant", value=0))
                    if len(args) != 2:
                        self._error(node, "range needs a stop or a start and stop")
                    loop_kind, item_kind = "range", Kind.INT
                elif (
                    isinstance(iterator, ast.Call)
                    and isinstance(iterator.func, ast.Attribute)
                    and iterator.func.attr == "subsets"
                    and not iterator.args
                ):
                    args = [
                        self._coerce(self._expression(iterator.func.value, env), Kind.BITS, node)
                    ]
                    loop_kind, item_kind = "subsets", Kind.BITS
                else:
                    self._error(node, "iterate over range(...) or mask.subsets()")
                if node.target.id in env:
                    self._error(
                        node, "loop variables cannot shadow existing values; choose a fresh name"
                    )
                inner = dict(env)
                inner[node.target.id] = item_kind
                loop, loop_result = self._block(node.body, inner, result)
                result = result or loop_result
                body.append(Statement("for", (node.target.id, loop_kind, tuple(args)), tuple(loop)))
            elif not isinstance(node, ast.Return):
                self._error(node, f"unsupported statement {type(node).__name__}")
        return body, result

    def _expression(self, node, env):
        if isinstance(node, ast.Constant):
            value = node.value
            kind = (
                Kind.BOOL
                if isinstance(value, bool)
                else Kind.INT
                if isinstance(value, int)
                else Kind.REAL
                if isinstance(value, float)
                else Kind.COMPLEX
                if isinstance(value, complex)
                else None
            )
            if kind is None:
                self._error(node, "only numeric constants are supported")
            return Expr(
                kind,
                "constant",
                value=(value.real, value.imag) if isinstance(value, complex) else value,
            )
        if isinstance(node, ast.Name):
            if node.id not in env:
                constant = self.globals.get(node.id)
                if isinstance(constant, bool | int | float | complex):
                    return self._expression(
                        ast.copy_location(ast.Constant(value=constant), node), env
                    )
                self._error(node, f"unknown value {node.id!r}")
            return Expr(env[node.id], "variable", value=node.id)
        if isinstance(node, ast.Attribute):
            receiver = self._expression(node.value, env)
            if receiver.kind == Kind.TERM:
                if node.attr == "bits":
                    return Expr(Kind.BITS, "bits", (receiver,))
                if node.attr == "n_units":
                    return Expr(Kind.INT, "units", (receiver,))
                if node.attr == "n_bits":
                    return Expr(Kind.INT, "width", (Expr(Kind.BITS, "bits", (receiver,)),))
                member = inspect.getattr_static(self.basis, node.attr, None)
                if isinstance(member, property):
                    fn = self._method(node.attr, [Kind.TERM])
                    return Expr(fn.result, "call", (receiver,), fn.name)
                if isinstance(member, bool | int | float | complex):
                    return self._expression(
                        ast.copy_location(ast.Constant(value=member), node), env
                    )
            if receiver.kind == Kind.BITS and node.attr in {"bits", "n_bits"}:
                return receiver if node.attr == "bits" else Expr(Kind.INT, "width", (receiver,))
            if receiver.kind == Kind.COMPLEX and node.attr in {"real", "imag"}:
                return Expr(Kind.REAL, node.attr, (receiver,))
            self._error(node, f"unsupported attribute {node.attr}")
        if isinstance(node, ast.Subscript):
            receiver = self._coerce(self._expression(node.value, env), Kind.BITS, node)
            if isinstance(node.slice, ast.Slice):
                sl = node.slice
                start = (
                    self._expression(sl.lower, env)
                    if sl.lower
                    else Expr(Kind.INT, "constant", value=0)
                )
                stop = (
                    self._expression(sl.upper, env)
                    if sl.upper
                    else Expr(Kind.INT, "width", (receiver,))
                )
                step = (
                    self._expression(sl.step, env)
                    if sl.step
                    else Expr(Kind.INT, "constant", value=1)
                )
                if step.op != "constant" or step.value < 1:
                    self._error(node, "slice steps must be positive constants")
                return Expr(Kind.BITS, "slice", (receiver, start, stop, step))
            return Expr(
                Kind.INT,
                "bit",
                (receiver, self._coerce(self._expression(node.slice, env), Kind.INT, node)),
            )
        if isinstance(node, ast.UnaryOp):
            value = self._expression(node.operand, env)
            op = {ast.USub: "neg", ast.Invert: "invert", ast.Not: "not"}.get(type(node.op))
            if (
                op is None
                or op == "not"
                and value.kind != Kind.BOOL
                or op == "invert"
                and value.kind not in {Kind.BITS, Kind.INT}
                or op == "neg"
                and value.kind not in SCALARS | {Kind.EXPANSION, Kind.TERM}
            ):
                self._error(node, "invalid unary operation")
            kind = Kind.EXPANSION if value.kind == Kind.TERM else value.kind
            return Expr(kind, op, (value,))
        if isinstance(node, ast.BinOp):
            a, b = self._expression(node.left, env), self._expression(node.right, env)
            op = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.FloorDiv: "floordiv",
                ast.Mod: "mod",
                ast.BitAnd: "and",
                ast.BitOr: "or",
                ast.BitXor: "xor",
                ast.LShift: "shl",
                ast.RShift: "shr",
                ast.Pow: "pow",
            }.get(type(node.op))
            if op is None:
                self._error(node, "unsupported binary operator")
            operators = {Kind.TERM, Kind.EXPANSION}
            if a.kind in operators or b.kind in operators:
                if op in {"add", "sub"}:
                    a, b = (
                        self._coerce(a, Kind.EXPANSION, node),
                        self._coerce(b, Kind.EXPANSION, node),
                    )
                elif op == "mul" and (a.kind in SCALARS or b.kind in SCALARS):
                    if b.kind in SCALARS:
                        a, b = b, a
                    a, b = (
                        self._coerce(a, Kind.COMPLEX, node),
                        self._coerce(b, Kind.EXPANSION, node),
                    )
                else:
                    self._error(node, "use .product(other) to multiply operators")
                return Expr(Kind.EXPANSION, op, (a, b))
            if Kind.BITS in {a.kind, b.kind}:
                if (
                    a.kind != Kind.BITS
                    or op not in {"and", "or", "xor", "shl", "shr"}
                    or b.kind not in {Kind.BITS, Kind.INT}
                ):
                    self._error(node, "invalid bitmask operation")
                return Expr(Kind.BITS, op, (a, b))
            if a.kind not in SCALARS or b.kind not in SCALARS:
                self._error(node, "expected scalar operands")
            if op in {"and", "or", "xor", "shl", "shr", "mod", "floordiv"}:
                if a.kind != Kind.INT or b.kind != Kind.INT:
                    self._error(node, "integer operation requires integer operands")
                kind = Kind.INT
            elif op == "pow":
                if b.kind != Kind.INT:
                    self._error(node, "powers need an integer exponent")
                kind = Kind.COMPLEX
            else:
                kind = (
                    Kind.COMPLEX
                    if Kind.COMPLEX in {a.kind, b.kind}
                    else Kind.REAL
                    if Kind.REAL in {a.kind, b.kind} or op == "div"
                    else Kind.INT
                )
            return Expr(kind, op, (a, b))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            a, b = self._expression(node.left, env), self._expression(node.comparators[0], env)
            op = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }.get(type(node.ops[0]))
            if op in {"eq", "ne"} and a.kind == b.kind and a.kind in {Kind.BITS, Kind.TERM}:
                return Expr(Kind.BOOL, op, (a, b))
            if op is None or a.kind not in SCALARS or b.kind not in SCALARS:
                self._error(node, "comparison needs scalar operands")
            return Expr(Kind.BOOL, op, (a, b))
        if isinstance(node, ast.BoolOp):
            args = tuple(
                self._coerce(self._expression(a, env), Kind.BOOL, node) for a in node.values
            )
            return Expr(Kind.BOOL, "all" if isinstance(node.op, ast.And) else "any", args)
        if isinstance(node, ast.Call):
            return self._call(node, env)
        self._error(node, f"unsupported expression {type(node).__name__}")

    def _call(self, node, env):
        args = tuple(self._expression(a, env) for a in node.args)
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in {"sin", "cos", "sqrt"} and len(args) == 1 and not node.keywords:
                if self.globals.get(name) is not getattr(math, name):
                    self._error(node, f"import {name} from propaq.math")
                return Expr(Kind.REAL, name, (self._coerce(args[0], Kind.REAL, node),))
            if (
                name == "BitMask"
                and len(args) == 1
                and len(node.keywords) == 1
                and node.keywords[0].arg == "n_bits"
            ):
                width = self._expression(node.keywords[0].value, env)
                return Expr(
                    Kind.BITS,
                    "mask",
                    (self._coerce(args[0], Kind.INT, node), self._coerce(width, Kind.INT, node)),
                )
            self._error(node, f"unsupported function {name}")
        if not isinstance(node.func, ast.Attribute) or node.keywords:
            self._error(node, "unsupported call")
        receiver = self._expression(node.func.value, env)
        name = node.func.attr
        if receiver.kind == Kind.COMPLEX and name == "conjugate" and not args:
            return Expr(Kind.COMPLEX, "conj", (receiver,))
        if receiver.kind == Kind.BITS and name == "interleave" and len(args) == 1:
            return Expr(Kind.BITS, "interleave", (receiver, self._coerce(args[0], Kind.BITS, node)))
        if (
            receiver.kind == Kind.BITS
            and not args
            and name in {"count", "any", "to_int", "prefix_parity"}
        ):
            kind = {
                "count": Kind.INT,
                "any": Kind.BOOL,
                "to_int": Kind.INT,
                "prefix_parity": Kind.BITS,
            }[name]
            return Expr(kind, name, (receiver,))
        if receiver.kind == Kind.TERM and name == "with_bits" and len(args) == 1:
            return Expr(Kind.TERM, "with_bits", (receiver, self._coerce(args[0], Kind.BITS, node)))
        if receiver.kind in {Kind.TERM, Kind.EXPANSION} and name in {"product", "adjoint"}:
            if name == "product" and len(args) == 1:
                self._method(name, [Kind.TERM, Kind.TERM])
                return Expr(
                    Kind.EXPANSION,
                    "product",
                    (
                        self._coerce(receiver, Kind.EXPANSION, node),
                        self._coerce(args[0], Kind.EXPANSION, node),
                    ),
                )
            if name == "adjoint" and not args:
                self._method(name, [Kind.TERM])
                return Expr(
                    Kind.EXPANSION, "adjoint", (self._coerce(receiver, Kind.EXPANSION, node),)
                )
        if receiver.kind == Kind.TERM and hasattr(self.basis, name):
            fn = self._method(name, [Kind.TERM, *(arg.kind for arg in args)])
            return Expr(fn.result, "call", (receiver, *args), fn.name)
        self._error(node, f"unsupported method {name} on {receiver.kind}")


def compile_basis(basis):
    """Validate and lower the algebra methods of a Basis subclass."""
    compiler = _Frontend(basis)
    for name, arguments in (
        ("product", [Kind.TERM, Kind.TERM]),
        ("adjoint", [Kind.TERM]),
        ("weight", [Kind.TERM]),
        ("overlap", [Kind.TERM, Kind.BITS]),
        ("conjugate", [Kind.TERM, Kind.TERM, Kind.REAL]),
    ):
        if not hasattr(basis, name):
            raise BasisCompileError(f"{basis.__name__} needs a {name} method")
        if name == "conjugate" and len(inspect.signature(getattr(basis, name)).parameters) == 4:
            arguments = [*arguments, Kind.COMPLEX]
        compiler._method(name, arguments)
    for name in ("keep", "noise_key"):
        if hasattr(basis, name):
            compiler._method(name, [Kind.TERM])
    if hasattr(basis, "noise"):
        compiler._method("noise", [Kind.TERM, Kind.REAL])
    state_width = basis.state_bits_per_unit()
    if state_width != 1:
        compiler.functions["__state_bits_per_unit"] = Function(
            "__state_bits_per_unit",
            (("self", Kind.TERM),),
            Kind.INT,
            (Statement("return", Expr(Kind.INT, "constant", value=state_width)),),
        )
    algebra = Algebra(
        basis.__name__,
        basis.bits_per_unit(),
        tuple(compiler.functions.values()),
        clifford_frame=basis.clifford_frame,
    )
    if not isinstance(basis.clifford_frame, bool):
        raise BasisCompileError("clifford_frame must be a boolean capability")
    if basis.clifford_frame:
        from propaq.compiler.passes.rotation import analyze_rotation

        if algebra.bits_per_unit != 2 or analyze_rotation(algebra) is None:
            raise BasisCompileError(
                "clifford_frame requires a Hermitian binary XOR basis with a real two-branch rotation"
            )
    return algebra
