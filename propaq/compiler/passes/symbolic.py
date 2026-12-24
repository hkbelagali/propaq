"""
Validate symbolic dependencies before lowering coefficient programs.
"""

from xdsl.dialects.builtin import ModuleOp

from propaq.compiler.dialects import (
    BITS,
    BOOL,
    INT,
    TERM,
    function_args,
    function_name,
    functions,
    literal,
    opcode,
    verify_program,
)
from propaq.compiler.dialects.ops import EmitOp, IfOp, LoopOp, ReturnOp, UnreachableOp, YieldOp
from propaq.compiler.frontend import BasisCompileError


def validate_symbolic(algebra: ModuleOp) -> None:
    """
    Reject angle dependencies that could alter control flow, keys, or bounds.
    """
    verify_program(algebra)
    definitions = {function_name(fn): fn for fn in functions(algebra)}
    active = set()

    def function_dependency(fn, argument_dependencies):
        name = function_name(fn)
        if name in active:
            raise BasisCompileError("recursive symbolic algebra calls are unsupported")
        active.add(name)
        env = dict(zip(function_args(fn), argument_dependencies))
        return_dependencies = []

        def value_dependency(value, local):
            return local.get(value, False)

        def run_block(block, local):
            for op in block.ops:
                if op.name.startswith("propaq.") and op.name.split(".", 1)[1] in {
                    "constant",
                    "cast",
                    "promote",
                    "call",
                    "bits",
                    "units",
                    "width",
                    "with_bits",
                    "slice",
                    "mask",
                    "bit",
                    "count",
                    "count_stride",
                    "any",
                    "any_stride",
                    "to_int",
                    "prefix_parity",
                    "interleave",
                    "real",
                    "imag",
                    "sin",
                    "cos",
                    "sqrt",
                    "conj",
                    "all",
                    "not",
                    "neg",
                    "invert",
                    "add",
                    "sub",
                    "mul",
                    "div",
                    "floordiv",
                    "mod",
                    "and",
                    "or",
                    "xor",
                    "shl",
                    "shr",
                    "pow",
                    "eq",
                    "ne",
                    "lt",
                    "le",
                    "gt",
                    "ge",
                    "product",
                    "adjoint",
                }:
                    deps = [value_dependency(arg, local) for arg in op.operands]
                    if opcode(op.results[0]) == "call":
                        dep = function_dependency(definitions[literal(op.results[0])], deps)
                    else:
                        dep = any(deps)
                    typ = op.results[0].type
                    if dep and typ == BOOL:
                        raise BasisCompileError(
                            "symbolic angles cannot determine control flow or boolean scalar coefficients"
                        )
                    if dep and typ in {TERM, BITS, INT}:
                        raise BasisCompileError(
                            "symbolic angles cannot determine operator keys or integer values"
                        )
                    local[op.results[0]] = dep
                elif isinstance(op, IfOp):
                    if value_dependency(op.condition[0], local):
                        raise BasisCompileError("symbolic angles cannot determine control flow")
                    results = []
                    for region in (op.then_region, op.else_region):
                        branch = dict(local)
                        ret = run_block(region.block, branch)
                        if ret is not None and ret[0] == "yield":
                            results.append(ret[1])
                    values = tuple(
                        any(result[i] for result in results) for i in range(len(op.results))
                    )
                    local.update(zip(op.results, values))
                elif isinstance(op, LoopOp):
                    count = op.n_bounds.value.data
                    bounds, initial = tuple(op.operands[:count]), tuple(op.operands[count:])
                    if any(value_dependency(value, local) for value in bounds):
                        raise BasisCompileError("symbolic angles cannot determine loop bounds")
                    carries = tuple(value_dependency(value, local) for value in initial)
                    body = op.body.block
                    for _ in range(len(carries) + 2):
                        loop_env = dict(local)
                        loop_env[body.args[0]] = False
                        loop_env.update(zip(body.args[1:], carries))
                        ret = run_block(body, loop_env)
                        if ret is None or ret[0] != "yield":
                            break
                        updated = tuple(a or b for a, b in zip(carries, ret[1]))
                        if updated == carries:
                            break
                        carries = updated
                    local.update(zip(op.results, carries))
                elif isinstance(op, ReturnOp):
                    dependencies = tuple(value_dependency(value, local) for value in op.values)
                    return_dependencies.append(dependencies)
                    return ("return", dependencies)
                elif isinstance(op, YieldOp):
                    return ("yield", tuple(value_dependency(value, local) for value in op.values))
                elif isinstance(op, EmitOp):
                    return ("emit", tuple(value_dependency(value, local) for value in op.values))
                elif isinstance(op, UnreachableOp):
                    return None
            return None

        run_block(fn.body.block, env)
        active.remove(name)
        return any(any(dependencies) for dependencies in return_dependencies)

    action = definitions["conjugate"]
    args = function_args(action)
    function_dependency(action, [False, False, True, *([False] * (len(args) - 3))])
