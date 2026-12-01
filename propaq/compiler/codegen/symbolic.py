"""Lower angle-independent operator structure with symbolic scalar coefficients."""

from propaq.compiler.codegen.rust import TYPES, _expression, _locals_of
from propaq.compiler.frontend import BasisCompileError
from propaq.compiler.ir import Kind

SCALARS = {Kind.REAL, Kind.COMPLEX}
SYMBOLIC_TYPES = TYPES | {
    Kind.REAL: "Scalar",
    Kind.COMPLEX: "Scalar",
    Kind.EXPANSION: "symbolic::Expansion<W>",
}


def validate_symbolic(algebra):
    """Reject symbolic angles that change control flow or operator keys."""
    functions = {fn.name: fn for fn in algebra.functions}

    def check(fn, arguments):
        env = dict(zip((name for name, _ in fn.arguments), arguments))

        def expression(node):
            if node.op == "variable":
                return env.get(node.value, False)
            dependencies = [expression(arg) for arg in node.args]
            if node.op == "call":
                dependent = check(functions[node.value], dependencies)
            else:
                dependent = any(dependencies)
            if dependent and node.kind == Kind.BOOL:
                raise BasisCompileError(
                    "symbolic angles cannot determine control flow or boolean scalar coefficients"
                )
            if dependent and node.kind in {Kind.TERM, Kind.BITS, Kind.INT}:
                raise BasisCompileError(
                    "symbolic angles cannot determine operator keys or integer values"
                )
            return dependent and node.kind != Kind.EXPANSION

        returns = []

        def statements(body):
            for statement in body:
                if statement.op == "assign":
                    name, value = statement.value
                    env[name] = expression(value)
                elif statement.op == "return":
                    returns.append(expression(statement.value))
                elif statement.op == "if":
                    if expression(statement.value):
                        raise BasisCompileError("symbolic angles cannot determine control flow")
                    before = dict(env)
                    statements(statement.body)
                    left = dict(env)
                    env.clear()
                    env.update(before)
                    statements(statement.otherwise)
                    for name, value in left.items():
                        env[name] = value or env.get(name, False)
                elif statement.op == "for":
                    name, _, bounds = statement.value
                    if any(expression(value) for value in bounds):
                        raise BasisCompileError("symbolic angles cannot determine loop bounds")
                    env[name] = False
                    head = dict(env)
                    while True:
                        env.clear()
                        env.update(head)
                        statements(statement.body)
                        joined = {
                            name: value or head.get(name, False) for name, value in env.items()
                        }
                        if joined == head:
                            break
                        head = joined
                    env.clear()
                    env.update(head)

        statements(fn.body)
        return any(returns)

    check(
        functions["conjugate"],
        [False, False, True, *([False] * (len(functions["conjugate"].arguments) - 3))],
    )


def _expr(node):
    op, kind = node.op, node.kind
    args = [_expr(a) for a in node.args]
    if op == "call":
        return f"symbolic_{node.value}::<W>({', '.join(args)})"
    if op == "variable" and kind in SCALARS | {Kind.EXPANSION}:
        return f"v_{node.value}.clone()"
    if op == "constant" and kind in SCALARS:
        return (
            f"Scalar::constant({_expression(node)})"
            if kind == Kind.COMPLEX
            else f"Scalar::real({float(node.value)!r})"
        )
    if op == "cast" and kind in SCALARS:
        if node.args[0].kind in SCALARS:
            return args[0]
        return f"Scalar::real((({args[0]}) as i64) as f64)"
    if op == "promote":
        return f"symbolic::term({args[0]})" if node.args[0].kind == Kind.TERM else "Vec::new()"
    if op == "product":
        return f"symbolic::product({args[0]}, {args[1]}, symbolic_product::<W>)"
    if op == "adjoint":
        return f"symbolic::adjoint({args[0]}, symbolic_adjoint::<W>)"
    if kind == Kind.EXPANSION:
        if op == "mul":
            return f"symbolic::scale({args[0]}, {args[1]})"
        if op == "neg":
            value = f"symbolic::term({args[0]})" if node.args[0].kind == Kind.TERM else args[0]
            return f"symbolic::scale(Scalar::real(-1.0), {value})"
        if op == "sub":
            args[1] = f"symbolic::scale(Scalar::real(-1.0), {args[1]})"
        return f"symbolic::add({args[0]}, {args[1]})"
    if kind in SCALARS:
        if op in {"real", "imag"}:
            return f"({args[0]}).{'real_part' if op == 'real' else 'imag_part'}()"
        if op in {"sin", "cos", "sqrt", "conj"}:
            return f"({args[0]}).{op}()"
        if op == "pow":
            base = args[0] if node.args[0].kind in SCALARS else f"Scalar::real(({args[0]}) as f64)"
            return f"({base}).powi({args[1]})"
        if op == "neg":
            return f"(-({args[0]}))"
        values = [
            v if a.kind in SCALARS else f"Scalar::real((({v}) as i64) as f64)"
            for a, v in zip(node.args, args)
        ]
        symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
        return f"(({values[0]}) {symbol} ({values[1]}))"
    if kind == Kind.BOOL and any(a.kind in SCALARS for a in node.args):
        if op in {"eq", "ne"}:
            values = [
                f'({v}).value().expect("angle-independent comparison")'
                if a.kind in SCALARS
                else f"Complex64::new((({v}) as i64) as f64, 0.0)"
                for a, v in zip(node.args, args)
            ]
        else:
            values = [
                f"({v}).real_value()" if a.kind in SCALARS else f"({v}) as f64"
                for a, v in zip(node.args, args)
            ]
        symbol = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
        return f"(({values[0]}) {symbol} ({values[1]}))"
    return _expression(node, _expr)


def _statements(body, indent=1):
    lines = []
    pad = "    " * indent
    for statement in body:
        if statement.op == "assign":
            name, value = statement.value
            lines.append(f"{pad}v_{name} = {_expr(value)};")
        elif statement.op == "return":
            lines.append(f"{pad}return {_expr(statement.value)};")
        elif statement.op == "if":
            lines.append(f"{pad}if {_expr(statement.value)} {{")
            lines.extend(_statements(statement.body, indent + 1))
            if statement.otherwise:
                lines.append(f"{pad}}} else {{")
                lines.extend(_statements(statement.otherwise, indent + 1))
            lines.append(f"{pad}}}")
        elif statement.op == "for":
            name, loop_kind, args = statement.value
            values = [_expr(arg) for arg in args]
            iterator = (
                f"{values[0]}..{values[1]}" if loop_kind == "range" else f"({values[0]}).subsets()"
            )
            lines.append(f"{pad}for v_{name} in {iterator} {{")
            lines.extend(_statements(statement.body, indent + 1))
            lines.append(f"{pad}}}")
    return lines


def emit_symbolic(algebra):
    """Generate an adapter for complex expansion-valued symbolic actions."""
    validate_symbolic(algebra)
    lines = ["use propaq_core::algebra::scalar::{self as symbolic, Scalar};"]
    for fn in algebra.functions:
        locals_ = _locals_of(fn.body)
        arguments = ", ".join(
            f"{'mut ' if name in locals_ else ''}v_{name}: {SYMBOLIC_TYPES[kind]}"
            for name, kind in fn.arguments
        )
        lines.extend(
            [
                "#[inline]",
                f"fn symbolic_{fn.name}<const W: usize>({arguments}) -> {SYMBOLIC_TYPES[fn.result]} {{",
            ]
        )
        for name, kind in locals_.items():
            if name not in dict(fn.arguments):
                lines.append(f"    let mut v_{name}: {SYMBOLIC_TYPES[kind]};")
        lines.extend(_statements(fn.body))
        lines.append("}")
    action = next(fn for fn in algebra.functions if fn.name == "conjugate")
    phased = len(action.arguments) == 4
    noise = any(fn.name == "noise" for fn in algebra.functions)
    capabilities = "const HAS_GENERATOR_PHASE: bool = true;" if phased else ""
    if noise:
        capabilities += """
    const HAS_NOISE_ACTION: bool = true;
    fn noise_action(ctx: &Self::GenContext, t: &BasisString<W>, mut emit: impl FnMut(BasisString<W>, Complex64)) {
        for (term, coefficient) in basis_noise(make_term(*t.words(),ctx.n_units),ctx.angle) {
            emit(BasisString::from_words(term.bits.words),coefficient);
        }
    }"""
    prepare_phase = (
        """
    fn prepare_phased_action(g: &BasisString<W>, n: usize, angle: f64, _: usize, generator_phase: Complex64) -> Self::GenContext {
        SymbolicContext { generator: *g, n_units: n, angle, generator_phase }
    }"""
        if phased
        else ""
    )
    adapter = """
pub struct SymbolicAction;
pub struct SymbolicContext<const W: usize> { generator: BasisString<W>, n_units: usize, angle: f64 $PHASE_FIELD }
impl<const W: usize> Basis<W> for SymbolicAction {
    const BITS_PER_UNIT: usize = <Compiled as Basis<W>>::BITS_PER_UNIT;
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = <Compiled as Basis<W>>::MAX_POSITIONS_PER_WEIGHT;
    const KIND: BasisKind = <Compiled as Basis<W>>::KIND;
    $CAPABILITIES
    const HAS_SYMBOLIC_ACTION: bool = true;
    const STATE_BITS_PER_UNIT: usize = <Compiled as Basis<W>>::STATE_BITS_PER_UNIT;
    const HAS_KEEP: bool = <Compiled as Basis<W>>::HAS_KEEP;
    const HAS_NOISE_KEY: bool = <Compiled as Basis<W>>::HAS_NOISE_KEY;
    fn noise_key(t: &BasisString<W>, n: usize) -> i64 { <Compiled as Basis<W>>::noise_key(t,n) }
    type GenContext = SymbolicContext<W>;
    type Rotation = NoRotation<SymbolicContext<W>>;

    fn prepare_action(g: &BasisString<W>, n: usize, angle: f64, _: usize) -> Self::GenContext { SymbolicContext { generator: *g, n_units: n, angle $PHASE_DEFAULT } }
    $PREPARE_PHASE
    fn generator(ctx: &Self::GenContext) -> &BasisString<W> { &ctx.generator }

    fn weight(t: &BasisString<W>, n: usize) -> u32 { <Compiled as Basis<W>>::weight(t,n) }
    fn trace(t: &BasisString<W>, n: usize, state: &[u64]) -> f64 { <Compiled as Basis<W>>::trace(t,n,state) }
    fn overlap(t: &BasisString<W>, n: usize, state: &[u64]) -> Complex64 { <Compiled as Basis<W>>::overlap(t,n,state) }
    fn canonical_key(t: &BasisString<W>, n: usize) -> BasisString<W> { <Compiled as Basis<W>>::canonical_key(t,n) }
    fn keep(t: &BasisString<W>, n: usize) -> i64 { <Compiled as Basis<W>>::keep(t,n) }
    fn action(ctx: &Self::GenContext, t: &BasisString<W>, mut emit: impl FnMut(BasisString<W>, Complex64)) {
        for (term, coefficient) in basis_conjugate(make_term(*t.words(),ctx.n_units),make_term(*ctx.generator.words(),ctx.n_units),ctx.angle $NUMERIC_PHASE) {
            emit(BasisString::from_words(term.bits.words),coefficient);
        }
    }
    fn symbolic_action(ctx: &Self::GenContext, angle: &Scalar, t: &BasisString<W>, mut emit: impl FnMut(BasisString<W>, Scalar)) {
        for (term, coefficient) in symbolic_conjugate(make_term(*t.words(),ctx.n_units),make_term(*ctx.generator.words(),ctx.n_units),angle.clone() $SYMBOLIC_PHASE) {
            emit(BasisString::from_words(term.bits.words),coefficient);
        }
    }
}
"""
    substitutions = {
        "$PHASE_FIELD": ", generator_phase: Complex64" if phased else "",
        "$PHASE_DEFAULT": ", generator_phase: Complex64::new(1.0,0.0)" if phased else "",
        "$CAPABILITIES": capabilities,
        "$PREPARE_PHASE": prepare_phase,
        "$NUMERIC_PHASE": ", ctx.generator_phase" if phased else "",
        "$SYMBOLIC_PHASE": ", Scalar::constant(ctx.generator_phase)" if phased else "",
    }
    for placeholder, value in substitutions.items():
        adapter = adapter.replace(placeholder, value)
    lines.append(adapter)
    return "\n".join(lines)
