"""
Lower ordinary basis methods directly to the Propaq xDSL dialect.
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from typing import TYPE_CHECKING

from xdsl.dialects.builtin import ArrayAttr, ModuleOp, StringAttr
from xdsl.ir import Block

from .dialects import BITS, BOOL, COMPLEX, EXPANSION, INT, REAL, TERM
from .dialects.module import make_function, make_module, verify_program
from .dialects.ops import (
    emit_value,
    make_if,
    make_loop,
    make_return,
    make_unreachable,
    make_value,
    make_yield,
)

if TYPE_CHECKING:
    from propaq.basis import Basis


class BasisCompileError(TypeError):
    """
    A basis method cannot be compiled.
    """


SCALARS = {INT, REAL, COMPLEX, BOOL}
RETURNS = {
    "product": EXPANSION,
    "adjoint": EXPANSION,
    "conjugate": EXPANSION,
    "noise": EXPANSION,
    "weight": INT,
    "overlap": COMPLEX,
    "commutes": BOOL,
    "keep": BOOL,
    "noise_key": INT,
}


class _Frontend:
    """
    Build function regions and expression SSA values while walking Python AST.
    """

    error_type: type[TypeError] = BasisCompileError
    return_types = RETURNS
    method_family = "basis"

    def __init__(self, basis):
        self.basis = basis
        self.functions = []
        self.signatures = {}
        self.active = set()
        self.current = ""
        self.source_file = "<unknown>"
        self.source_line = 0
        self.globals = {}
        self.mutated_arguments = set()
        self.argument_names = set()

    def _error(self, node, message):
        line = self.source_line + getattr(node, "lineno", 1) - 1
        raise self.error_type(f"{self.basis.__name__}.{self.current}:{line}: {message}")

    @staticmethod
    def _type(value):
        return value.type

    def _method(self, name, arguments):
        if name in self.signatures:
            signature = self.signatures[name]
            if signature[0] != tuple(arguments):
                raise self.error_type(f"inconsistent argument types for {name}")
            return signature
        if name in self.active:
            raise self.error_type(f"recursive {self.method_family} method {name} is unsupported")
        member = inspect.getattr_static(self.basis, name)
        fn = member.fget if isinstance(member, property) else member
        try:
            lines, first = inspect.getsourcelines(fn)
        except (OSError, TypeError) as exc:
            raise self.error_type(f"cannot read source for {self.basis.__name__}.{name}") from exc
        node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if not isinstance(node, ast.FunctionDef):
            raise self.error_type(f"{name} must be an ordinary function")
        names = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
        if (
            len(names) != len(arguments)
            or node.args.vararg
            or node.args.kwarg
            or node.args.kwonlyargs
        ):
            raise self.error_type(f"wrong signature for {self.basis.__name__}.{name}")
        previous = self.current, self.source_line, self.source_file, self.globals
        self.current, self.source_line = name, first
        self.source_file = inspect.getsourcefile(fn) or "<unknown>"
        self.globals = fn.__globals__
        previous_mutated = self.mutated_arguments
        previous_arguments = self.argument_names
        self.mutated_arguments = set()
        self.argument_names = set(names)
        self.active.add(name)
        block = Block(arg_types=arguments)
        env = dict(zip(names, block.args))
        try:
            result, returns = self._block(node.body, env, block, self.return_types.get(name))
            if result is None or not returns:
                self._error(node, "every path must return a value")
            result = self.return_types.get(name, result)
            function = make_function(name, names, arguments, result, block)
            mutated = [arg_name for arg_name in names if arg_name in self.mutated_arguments]
            if mutated:
                function.attributes["propaq.mutated_arguments"] = ArrayAttr(
                    [StringAttr(arg_name) for arg_name in mutated]
                )
            self.functions.append(function)
            self.signatures[name] = (tuple(arguments), result)
            return self.signatures[name]
        finally:
            self.active.remove(name)
            self.current, self.source_line, self.source_file, self.globals = previous
            self.mutated_arguments = previous_mutated
            self.argument_names = previous_arguments

    def _coerce(self, value, target, node):
        source = self._type(value)
        if source == target:
            return value
        if target == BOOL:
            self._error(node, "conditions must be boolean; use .any() for a bitmask")
        if target == EXPANSION and source in SCALARS | {TERM}:
            if source != TERM and not (self._is_constant_zero(value)):
                self._error(
                    node, "a scalar alone is not an operator expansion; multiply it by a term"
                )
            return make_value("promote", target, (value,), location=self._loc(node))
        if target in SCALARS and source in SCALARS:
            if source == COMPLEX and target != COMPLEX:
                self._error(node, "cannot implicitly discard a complex component")
            if target == INT and source not in {INT, BOOL}:
                self._error(node, "cannot implicitly narrow a scalar to an integer")
            return make_value("cast", target, (value,), location=self._loc(node))
        self._error(node, f"expected {target}, got {source}")

    def _is_constant_zero(self, value):
        from .dialects.ops import literal, opcode

        return opcode(value) == "constant" and literal(value) == 0

    def _block(self, nodes, env, block, result_type=None):
        returns = False
        for node in nodes:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, ast.Return):
                value = self._expression(node.value, env)
                result_type = result_type or self._type(value)
                value = self._coerce(value, result_type, node)
                emit_value(block, value)
                block.add_op(make_return([value], location=self._loc(node)))
                returns = True
                break
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                value = self._expression(node.value, env)
                if name in env:
                    value = self._coerce(value, self._type(env[name]), node)
                    if name in self.argument_names:
                        self.mutated_arguments.add(name)
                value.name_hint = name
                emit_value(block, value)
                env[name] = value
                continue
            if isinstance(node, ast.If):
                cond = self._coerce(self._expression(node.test, env), BOOL, node)
                emit_value(block, cond)
                yes_block = Block()
                no_block = Block()
                yes_env, no_env = dict(env), dict(env)
                yes_type, yes_returns = self._block(node.body, yes_env, yes_block, result_type)
                no_type, no_returns = self._block(
                    node.orelse, no_env, no_block, result_type or yes_type
                )
                result_type = result_type or yes_type or no_type
                if yes_returns and no_returns:
                    block.add_op(make_if(cond, yes_block, no_block, location=self._loc(node)))
                    block.add_op(make_unreachable(location=self._loc(node)))
                    returns = True
                    break
                if yes_returns:
                    names = [
                        name
                        for name, value in no_env.items()
                        if name not in env or value is not env[name]
                    ]
                    values = [no_env[name] for name in names]
                    for value in values:
                        emit_value(no_block, value)
                    no_block.add_op(make_yield(values, location=self._loc(node)))
                    op = make_if(
                        cond,
                        yes_block,
                        no_block,
                        [self._type(value) for value in values],
                        location=self._loc(node),
                    )
                    block.add_op(op)
                    env.update(zip(names, op.results))
                    for name, value in zip(names, op.results):
                        value.name_hint = name
                    continue
                if no_returns:
                    names = [
                        name
                        for name, value in yes_env.items()
                        if name not in env or value is not env[name]
                    ]
                    values = [yes_env[name] for name in names]
                    for value in values:
                        emit_value(yes_block, value)
                    yes_block.add_op(make_yield(values, location=self._loc(node)))
                    op = make_if(
                        cond,
                        yes_block,
                        no_block,
                        [self._type(value) for value in values],
                        location=self._loc(node),
                    )
                    block.add_op(op)
                    env.update(zip(names, op.results))
                    for name, value in zip(names, op.results):
                        value.name_hint = name
                    continue
                names = [
                    name
                    for name in yes_env
                    if name in no_env
                    and (
                        name not in env
                        or yes_env[name] is not env[name]
                        or no_env[name] is not env[name]
                    )
                ]
                if any(self._type(yes_env[n]) != self._type(no_env[n]) for n in names):
                    self._error(node, "branches give a variable different types")
                types = [self._type(yes_env[n]) for n in names]
                yes_values = [yes_env[n] for n in names]
                no_values = [no_env[n] for n in names]
                for v in yes_values:
                    emit_value(yes_block, v)
                for v in no_values:
                    emit_value(no_block, v)
                yes_block.add_op(make_yield(yes_values, location=self._loc(node)))
                no_block.add_op(make_yield(no_values, location=self._loc(node)))
                op = make_if(cond, yes_block, no_block, types, location=self._loc(node))
                block.add_op(op)
                env.update(zip(names, op.results))
                for name, value in zip(names, op.results):
                    value.name_hint = name
                continue
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                iterator = node.iter
                if (
                    isinstance(iterator, ast.Call)
                    and isinstance(iterator.func, ast.Name)
                    and iterator.func.id == "range"
                    and not iterator.keywords
                ):
                    bounds = [
                        self._coerce(self._expression(a, env), INT, node) for a in iterator.args
                    ]
                    if len(bounds) == 1:
                        bounds.insert(
                            0, make_value("constant", INT, value=0, location=self._loc(node))
                        )
                    if len(bounds) != 2:
                        self._error(node, "range needs a stop or a start and stop")
                    kind, item_type = "range", INT
                elif (
                    isinstance(iterator, ast.Call)
                    and isinstance(iterator.func, ast.Attribute)
                    and iterator.func.attr == "subsets"
                    and not iterator.args
                    and not iterator.keywords
                ):
                    bounds = [self._coerce(self._expression(iterator.func.value, env), BITS, node)]
                    kind, item_type = "subsets", BITS
                else:
                    self._error(node, "iterate over range(...) or mask.subsets()")
                if node.target.id in env:
                    self._error(
                        node, "loop variables cannot shadow existing values; choose a fresh name"
                    )
                for bound in bounds:
                    emit_value(block, bound)
                names = [name for name in env if name in self._assigned_names(node.body)]
                initial = [env[name] for name in names]
                body = Block(arg_types=[item_type, *(self._type(v) for v in initial)])
                inner = dict(env)
                inner.update(zip(names, body.args[1:]))
                inner[node.target.id] = body.args[0]
                loop_result, body_returns = self._block(node.body, inner, body, result_type)
                result_type = result_type or loop_result
                if not body_returns:
                    body.add_op(make_yield([inner[n] for n in names], location=self._loc(node)))
                loop = make_loop(kind, bounds, initial, body, location=self._loc(node))
                block.add_op(loop)
                env.update(zip(names, loop.results))
                for name, value in zip(names, loop.results):
                    value.name_hint = name
                continue
            if isinstance(node, ast.Expr) and self._expression_statement(node, env, block):
                continue
            self._error(node, f"unsupported statement {type(node).__name__}")
        return result_type, returns

    def _expression_statement(self, node, env, block):
        return False

    @staticmethod
    def _assigned_names(nodes):
        """
        Find names assigned in a structured region, excluding loop indices.
        """
        result = set()
        for node in nodes:
            if isinstance(node, ast.Assign):
                result.update(target.id for target in node.targets if isinstance(target, ast.Name))
            elif isinstance(node, ast.If):
                result.update(_Frontend._assigned_names(node.body))
                result.update(_Frontend._assigned_names(node.orelse))
            elif isinstance(node, ast.For):
                result.update(_Frontend._assigned_names(node.body))
        return result

    def _loc(self, node):
        from xdsl.dialects.builtin import FileLineColLoc, IntAttr, StringAttr

        line = self.source_line + getattr(node, "lineno", 1) - 1
        return FileLineColLoc(
            StringAttr(self.source_file),
            IntAttr(line),
            IntAttr(getattr(node, "col_offset", 0) + 1),
        )

    def _expression(self, node, env):
        loc = self._loc(node)
        if isinstance(node, ast.Constant):
            value = node.value
            typ = (
                BOOL
                if isinstance(value, bool)
                else INT
                if isinstance(value, int)
                else REAL
                if isinstance(value, float)
                else COMPLEX
                if isinstance(value, complex)
                else None
            )
            if typ is None:
                self._error(node, "only numeric constants are supported")
            if typ == INT and not -(1 << 63) <= value < 1 << 63:
                self._error(
                    node, "scalar integer constants must fit in i64; pass wide masks as terms"
                )
            if isinstance(value, complex):
                value = (value.real, value.imag)
            return make_value("constant", typ, value=value, location=loc)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            constant = self.globals.get(node.id)
            if isinstance(constant, bool | int | float | complex):
                return self._expression(ast.copy_location(ast.Constant(value=constant), node), env)
            self._error(node, f"unknown value {node.id!r}")
        if isinstance(node, ast.Attribute):
            return self._attribute_value(node, self._expression(node.value, env))
        if isinstance(node, ast.Subscript):
            return self._subscript(node, env)
        if isinstance(node, ast.UnaryOp):
            operand = self._expression(node.operand, env)
            typ = self._type(operand)
            op = {ast.USub: "neg", ast.Invert: "invert", ast.Not: "not"}.get(type(node.op))
            if (
                op is None
                or op == "not"
                and typ != BOOL
                or op == "invert"
                and typ not in {BITS, INT}
                or op == "neg"
                and typ not in SCALARS | {EXPANSION, TERM}
            ):
                self._error(node, "invalid unary operation")
            result_type = EXPANSION if typ == TERM else INT if op == "neg" and typ == BOOL else typ
            return make_value(op, result_type, (operand,), location=loc)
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
            return self._binary_value(op, a, b, node)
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
            return self._comparison_value(op, a, b, node)
        if isinstance(node, ast.IfExp):
            condition = self._coerce(self._expression(node.test, env), BOOL, node)
            yes = self._expression(node.body, env)
            no = self._coerce(self._expression(node.orelse, env), self._type(yes), node)
            blocks = [Block(), Block()]
            for branch, selected in zip(blocks, (yes, no), strict=True):
                emit_value(branch, selected)
                branch.add_op(make_yield([selected], location=loc))
            return make_if(condition, *blocks, [self._type(yes)], location=loc).results[0]
        if isinstance(node, ast.BoolOp):
            result = self._coerce(self._expression(node.values[0], env), BOOL, node)
            for right_node in node.values[1:]:
                then_block, else_block = Block(), Block()
                if isinstance(node.op, ast.And):
                    right = self._coerce(self._expression(right_node, env), BOOL, node)
                    emit_value(then_block, right)
                    then_block.add_op(make_yield([right], location=loc))
                    else_block.add_op(make_yield([result], location=loc))
                else:
                    then_block.add_op(make_yield([result], location=loc))
                    right = self._coerce(self._expression(right_node, env), BOOL, node)
                    emit_value(else_block, right)
                    else_block.add_op(make_yield([right], location=loc))
                result = make_if(
                    result,
                    then_block,
                    else_block,
                    [BOOL],
                    location=loc,
                ).results[0]
            return result
        if isinstance(node, ast.Call):
            return self._call(node, env)
        self._error(node, f"unsupported expression {type(node).__name__}")

    def _attribute_value(self, node, receiver):
        loc = self._loc(node)
        typ = self._type(receiver)
        if typ == TERM:
            if node.attr == "bits":
                return make_value("bits", BITS, (receiver,), location=loc)
            if node.attr == "n_units":
                return make_value("units", INT, (receiver,), location=loc)
            if node.attr == "n_bits":
                return make_value(
                    "width",
                    INT,
                    (make_value("bits", BITS, (receiver,), location=loc),),
                    location=loc,
                )
            member = inspect.getattr_static(self.basis, node.attr, None)
            if isinstance(member, property):
                args, result = self._method(node.attr, [TERM])
                return make_value("call", result, (receiver,), value=node.attr, location=loc)
            if isinstance(member, bool | int | float | complex):
                return self._expression(ast.copy_location(ast.Constant(value=member), node), {})
        if typ == BITS and node.attr in {"bits", "n_bits"}:
            return (
                receiver
                if node.attr == "bits"
                else make_value("width", INT, (receiver,), location=loc)
            )
        if typ == COMPLEX and node.attr in {"real", "imag"}:
            return make_value(node.attr, REAL, (receiver,), location=loc)
        self._error(node, f"unsupported attribute {node.attr}")

    def _subscript(self, node, env):
        return self._subscript_value(node, self._expression(node.value, env), env)

    def _subscript_value(self, node, receiver, env):
        loc = self._loc(node)
        receiver = self._coerce(receiver, BITS, node)
        if isinstance(node.slice, ast.Slice):
            sl = node.slice
            start = (
                self._expression(sl.lower, env)
                if sl.lower
                else make_value("constant", INT, value=0, location=loc)
            )
            stop = (
                self._expression(sl.upper, env)
                if sl.upper
                else make_value("width", INT, (receiver,), location=loc)
            )
            step = (
                self._expression(sl.step, env)
                if sl.step
                else make_value("constant", INT, value=1, location=loc)
            )
            from .dialects.ops import literal, opcode

            if opcode(step) != "constant" or literal(step) < 1:
                self._error(node, "slice steps must be positive constants")
            return make_value("slice", BITS, (receiver, start, stop, step), location=loc)
        return make_value(
            "bit",
            INT,
            (receiver, self._coerce(self._expression(node.slice, env), INT, node)),
            location=loc,
        )

    def _binary_value(self, op, a, b, node):
        loc = self._loc(node)
        ta, tb = self._type(a), self._type(b)
        if ta in {TERM, EXPANSION} or tb in {TERM, EXPANSION}:
            if op in {"add", "sub"}:
                a, b = self._coerce(a, EXPANSION, node), self._coerce(b, EXPANSION, node)
                result = EXPANSION
            elif op == "mul" and (ta in SCALARS or tb in SCALARS):
                if tb in SCALARS:
                    a, b = b, a
                    ta, tb = tb, ta
                a, b = self._coerce(a, COMPLEX, node), self._coerce(b, EXPANSION, node)
                result = EXPANSION
            else:
                self._error(node, "use .product(other) to multiply operators")
        elif BITS in {ta, tb}:
            if ta != BITS or op not in {"and", "or", "xor", "shl", "shr"} or tb not in {BITS, INT}:
                self._error(node, "invalid bitmask operation")
            result = BITS
        else:
            if ta not in SCALARS or tb not in SCALARS:
                self._error(node, "expected scalar operands")
            if op in {"and", "or", "xor", "shl", "shr", "mod", "floordiv"}:
                if ta != INT or tb != INT:
                    self._error(node, "integer operation requires integer operands")
                result = INT
            elif op == "pow":
                if tb != INT:
                    self._error(node, "powers need an integer exponent")
                result = COMPLEX
            else:
                result = (
                    COMPLEX
                    if COMPLEX in {ta, tb}
                    else REAL
                    if REAL in {ta, tb} or op == "div"
                    else INT
                )
        return make_value(op, result, (a, b), location=loc)

    def _comparison_value(self, op, a, b, node):
        loc = self._loc(node)
        ta, tb = self._type(a), self._type(b)
        if op in {"eq", "ne"} and ta == tb and ta in {BITS, TERM}:
            return make_value(op, BOOL, (a, b), location=loc)
        if op is None or ta not in SCALARS or tb not in SCALARS:
            self._error(node, "comparison needs scalar operands")
        return make_value(op, BOOL, (a, b), location=loc)

    def _call(self, node, env):
        args = tuple(self._expression(a, env) for a in node.args)
        loc = self._loc(node)
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in {"sin", "cos", "sqrt"} and len(args) == 1 and not node.keywords:
                if self.globals.get(name) is not getattr(math, name):
                    self._error(node, f"import {name} from propaq.math")
                return make_value(name, REAL, (self._coerce(args[0], REAL, node),), location=loc)
            if (
                name == "BitMask"
                and len(args) == 1
                and len(node.keywords) == 1
                and node.keywords[0].arg == "n_bits"
            ):
                width = self._expression(node.keywords[0].value, env)
                return make_value(
                    "mask",
                    BITS,
                    (self._coerce(args[0], INT, node), self._coerce(width, INT, node)),
                    location=loc,
                )
            self._error(node, f"unsupported function {name}")
        if not isinstance(node.func, ast.Attribute) or node.keywords:
            self._error(node, "unsupported call")
        receiver = self._expression(node.func.value, env)
        return self._method_call(node, receiver, args)

    def _method_call(self, node, receiver, args):
        loc = self._loc(node)
        typ = self._type(receiver)
        name = node.func.attr
        if typ == COMPLEX and name == "conjugate" and not args:
            return make_value("conj", COMPLEX, (receiver,), location=loc)
        if typ == BITS and name == "interleave" and len(args) == 1:
            return make_value(
                "interleave", BITS, (receiver, self._coerce(args[0], BITS, node)), location=loc
            )
        if typ == BITS and not args and name in {"count", "any", "to_int", "prefix_parity"}:
            result = {"count": INT, "any": BOOL, "to_int": INT, "prefix_parity": BITS}[name]
            return make_value(name, result, (receiver,), location=loc)
        if typ == TERM and name == "with_bits" and len(args) == 1:
            return make_value(
                "with_bits", TERM, (receiver, self._coerce(args[0], BITS, node)), location=loc
            )
        if typ in {TERM, EXPANSION} and name in {"product", "adjoint"}:
            if name == "product" and len(args) == 1:
                self._method(name, [TERM, TERM])
                return make_value(
                    "product",
                    EXPANSION,
                    (
                        self._coerce(receiver, EXPANSION, node),
                        self._coerce(args[0], EXPANSION, node),
                    ),
                    location=loc,
                )
            if name == "adjoint" and not args:
                self._method(name, [TERM])
                return make_value(
                    "adjoint", EXPANSION, (self._coerce(receiver, EXPANSION, node),), location=loc
                )
        if typ == TERM and hasattr(self.basis, name):
            _, result = self._method(name, [TERM, *[self._type(a) for a in args]])
            return make_value("call", result, (receiver, *args), value=name, location=loc)
        self._error(node, f"unsupported method {name} on {typ}")


def compile_basis(basis: type[Basis]) -> ModuleOp:
    """
    Validate and lower a Basis subclass to a verified xDSL module.

    Args:
        basis: Basis class whose methods the frontend traces.

    Returns:
        A verified xDSL module with one function per traced basis method.

    Raises:
        BasisCompileError: If a required method is missing, a method uses unsupported
            syntax, or the Clifford frame declaration is inconsistent.
        TypeError: If the basis layout requires configuration.
    """
    width = basis.bits_per_unit()
    compiler = _Frontend(basis)
    for name, args in (
        ("product", [TERM, TERM]),
        ("adjoint", [TERM]),
        ("weight", [TERM]),
        ("overlap", [TERM, BITS]),
        ("conjugate", [TERM, TERM, REAL]),
    ):
        if not hasattr(basis, name):
            raise BasisCompileError(f"{basis.__name__} needs a {name} method")
        if name == "conjugate" and len(inspect.signature(getattr(basis, name)).parameters) == 4:
            args = [*args, COMPLEX]
        compiler._method(name, args)
    for name in ("keep", "noise_key"):
        if hasattr(basis, name):
            compiler._method(name, [TERM])
    if hasattr(basis, "noise"):
        compiler._method("noise", [TERM, REAL])
    if not isinstance(basis.clifford_frame, bool):
        raise BasisCompileError("clifford_frame must be a boolean capability")
    state_width = basis.state_bits_per_unit()
    if state_width != 1:
        block = Block(arg_types=[TERM])
        constant = make_value("constant", INT, value=state_width)
        emit_value(block, constant)
        block.add_op(make_return([constant]))
        compiler.functions.append(
            make_function("__state_bits_per_unit", ["self"], [TERM], INT, block)
        )
    module = make_module(
        basis.__name__,
        width,
        compiler.functions,
        clifford_frame=basis.clifford_frame,
    )
    if basis.clifford_frame:
        from propaq.compiler.passes.rotation import analyze_rotation

        if width != 2 or analyze_rotation(module) is None:
            raise BasisCompileError(
                "clifford_frame requires a Hermitian binary XOR basis with a real two-branch rotation"
            )
    verify_program(module)
    return module
