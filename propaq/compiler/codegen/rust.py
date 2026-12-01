"""Lower typed algebra IR to Rust kernels."""

from propaq.compiler.ir import Function, Kind
from propaq.compiler.passes.analysis import (
    _GateFacts,
    hoist_gate_values,
    optimize_function,
    unchanged_fold,
)
from propaq.compiler.passes.fold import linear_mask
from propaq.compiler.passes.kernel import lower
from propaq.compiler.passes.rotation import analyze_rotation
from propaq.compiler.passes.storage import positions_per_weight

TYPES = {
    Kind.BITS: "Mask<W>",
    Kind.INT: "i64",
    Kind.REAL: "f64",
    Kind.COMPLEX: "Complex64",
    Kind.BOOL: "bool",
    Kind.TERM: "Term<W>",
    Kind.EXPANSION: "Expansion<W>",
}


def _cast(code, source, target):
    if source == target:
        return code
    if source == Kind.BOOL and target in {Kind.REAL, Kind.COMPLEX}:
        code, source = f"(({code}) as i64)", Kind.INT
    if target == Kind.COMPLEX:
        return f"Complex64::new(({code}) as f64, 0.0)"
    if source == Kind.COMPLEX:
        raise TypeError("cannot narrow a complex scalar")
    return f"(({code}) as {TYPES[target]})"


def _literal(node):
    if node.op == "constant":
        return complex(*node.value) if node.kind == Kind.COMPLEX else complex(node.value)
    if node.op == "neg":
        value = _literal(node.args[0])
        return -value if value is not None else None
    return None


def _expression(node, recurse=None):
    op, kind = node.op, node.kind
    recurse = recurse or _expression
    args = [recurse(arg) for arg in node.args]
    if op == "constant":
        if kind == Kind.COMPLEX:
            return f"Complex64::new({float(node.value[0])!r}, {float(node.value[1])!r})"
        if kind == Kind.BOOL:
            return str(node.value).lower()
        if kind == Kind.INT:
            if not -(1 << 63) <= node.value < 1 << 63:
                raise TypeError(
                    "scalar integer constants must fit in i64; pass wide masks as terms"
                )
            return f"{node.value}i64"
        return f"{node.value!r}f64"
    if op == "variable":
        return f"v_{node.value}" + (".clone()" if kind == Kind.EXPANSION else "")
    if op == "cast":
        return _cast(args[0], node.args[0].kind, kind)
    if op == "promote":
        return f"action::term({args[0]})" if node.args[0].kind == Kind.TERM else "Vec::new()"
    if op == "call":
        return f"basis_{node.value}::<W>({', '.join(args)})"
    if op in {"bits", "units", "width"}:
        field = {"bits": "bits", "units": "n_units", "width": "n_bits"}[op]
        return f"({args[0]}).{field}" + (" as i64" if op == "width" else "")
    if op == "with_bits":
        return f"({args[0]}).with_bits({args[1]})"
    if op == "slice":
        return f"({args[0]}).slice({', '.join(args[1:])})"
    if op == "mask":
        return f"Mask::<W>::scalar({args[0]}, {args[1]})"
    if (
        op
        in {"bit", "count", "count_stride", "any_stride", "to_int", "prefix_parity", "interleave"}
        or op == "any"
        and len(args) == 1
        and node.args[0].kind == Kind.BITS
    ):
        method = "integer" if op == "to_int" else op
        return f"({args[0]}).{method}({', '.join(args[1:])})"
    if op in {"real", "imag"}:
        return f"({args[0]}).{'re' if op == 'real' else 'im'}"
    if op in {"sin", "cos", "sqrt", "conj"}:
        return f"({args[0]}).{op}()"
    if op in {"all", "any"}:
        return "(" + (" && " if op == "all" else " || ").join(args) + ")"
    if op in {"neg", "not", "invert"}:
        if kind == Kind.EXPANSION:
            value = f"action::term({args[0]})" if node.args[0].kind == Kind.TERM else args[0]
            return f"action::scale(Complex64::new(-1.0, 0.0), {value})"
        if kind == Kind.BITS:
            return f"({args[0]}).invert()"
        return f"({'-' if op == 'neg' else '!'}({args[0]}))"
    if op == "product":
        return f"action::product({args[0]}, {args[1]}, basis_product::<W>)"
    if op == "adjoint":
        return f"action::adjoint({args[0]}, basis_adjoint::<W>)"
    if kind == Kind.EXPANSION:
        if op == "mul":
            return f"action::scale({args[0]}, {args[1]})"
        if op == "sub":
            args[1] = f"action::scale(Complex64::new(-1.0, 0.0), {args[1]})"
        return f"action::add({args[0]}, {args[1]})"
    if kind == Kind.BITS:
        if op in {"shl", "shr"}:
            return f"({args[0]}).shift({args[1]}, {str(op == 'shl').lower()})"
        if node.args[1].kind == Kind.INT:
            args[1] = f"Mask::<W>::scalar({args[1]}, ({args[0]}).n_bits as i64)"
        return f"({args[0]}).{op}({args[1]})"
    if op == "pow":
        root = _literal(node.args[0])
        if root in {-1, 1j, -1j}:
            period = 2 if root == -1 else 4
            phases = [root**index for index in range(period)]
            values = ", ".join(f"Complex64::new({p.real!r}, {p.imag!r})" for p in phases)
            return f"([{values}])[(({args[1]}).rem_euclid({period})) as usize]"
        base = _cast(args[0], node.args[0].kind, Kind.COMPLEX)
        return f"({base}).powi(({args[1]}) as i32)"
    if op == "mod":
        if node.args[1].op != "constant" or node.args[1].value < 0:
            return f"{{ let a = {args[0]}; let b = {args[1]}; let r = a % b; if r != 0 && (r < 0) != (b < 0) {{ r + b }} else {{ r }} }}"
        return f"({args[0]}).rem_euclid({args[1]})"
    if op == "floordiv":
        if node.args[1].op != "constant" or node.args[1].value < 0:
            return f"{{ let a = {args[0]}; let b = {args[1]}; let q = a / b; let r = a % b; if r != 0 && (r < 0) != (b < 0) {{ q - 1 }} else {{ q }} }}"
        return f"({args[0]}).div_euclid({args[1]})"
    scalar_kind = kind
    if op in {"eq", "ne"} and node.args[0].kind in {Kind.BITS, Kind.TERM}:
        return f"(({args[0]}) {'==' if op == 'eq' else '!='} ({args[1]}))"
    if kind == Kind.BOOL:
        scalar_kind = (
            Kind.COMPLEX
            if any(a.kind == Kind.COMPLEX for a in node.args)
            else Kind.REAL
            if any(a.kind == Kind.REAL for a in node.args)
            else Kind.INT
        )
    args = [_cast(code, arg.kind, scalar_kind) for code, arg in zip(args, node.args)]
    symbol = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
        "and": "&",
        "or": "|",
        "xor": "^",
        "shl": "<<",
        "shr": ">>",
        "eq": "==",
        "ne": "!=",
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
    }[op]
    return f"(({args[0]}) {symbol} ({args[1]}))"


def _statements(body, indent=1):
    lines = []
    pad = "    " * indent
    for statement in body:
        if statement.op == "assign":
            name, value = statement.value
            lines.append(f"{pad}v_{name} = {_expression(value)};")
        elif statement.op == "return":
            lines.append(f"{pad}return {_expression(statement.value)};")
        elif statement.op == "emit_return":
            lines.extend(_emit(statement.value, None, indent))
            lines.append(f"{pad}return;")
        elif statement.op == "if":
            lines.append(f"{pad}if {_expression(statement.value)} {{")
            lines.extend(_statements(statement.body, indent + 1))
            if statement.otherwise:
                lines.append(f"{pad}}} else {{")
                lines.extend(_statements(statement.otherwise, indent + 1))
            lines.append(f"{pad}}}")
        elif statement.op == "for":
            name, loop_kind, args = statement.value
            values = [_expression(arg) for arg in args]
            iterator = (
                f"{values[0]}..{values[1]}" if loop_kind == "range" else f"({values[0]}).subsets()"
            )
            lines.append(f"{pad}for v_{name} in {iterator} {{")
            lines.extend(_statements(statement.body, indent + 1))
            lines.append(f"{pad}}}")
    return lines


def _emit(node, factor, indent):
    pad = "    " * indent
    if node.op == "promote":
        if node.args[0].kind == Kind.TERM:
            return [
                f"{pad}emit({_expression(node.args[0])}, {factor or 'Complex64::new(1.0, 0.0)'});"
            ]
        return []
    if node.op in {"add", "sub"}:
        rhs_factor = (
            factor
            if node.op == "add"
            else (f"-({factor})" if factor else "Complex64::new(-1.0, 0.0)")
        )
        return _emit(node.args[0], factor, indent) + _emit(node.args[1], rhs_factor, indent)
    if node.op == "mul":
        scalar = _expression(node.args[0])
        return _emit(node.args[1], f"({factor}) * ({scalar})" if factor else scalar, indent)
    if node.op == "product" and all(
        arg.op == "promote" and arg.args[0].kind == Kind.TERM for arg in node.args
    ):
        a, b = (_expression(arg.args[0]) for arg in node.args)
        scaled = f"c * ({factor})" if factor else "c"
        return [f"{pad}basis_product_emit::<W>({a}, {b}, |term, c| emit(term, {scaled})); "]
    if (
        node.op == "adjoint"
        and node.args[0].op == "promote"
        and node.args[0].args[0].kind == Kind.TERM
    ):
        scaled = f"c * ({factor})" if factor else "c"
        return [
            f"{pad}basis_adjoint_emit::<W>({_expression(node.args[0].args[0])}, |term, c| emit(term, {scaled})); "
        ]
    scaled = f"c * ({factor})" if factor else "c"
    return [f"{pad}for (term, c) in {_expression(node)} {{ emit(term, {scaled}); }}"]


def _locals_of(body):
    names = {}
    for statement in body:
        if statement.op == "assign":
            name, value = statement.value
            names[name] = value.kind
        names.update(_locals_of(statement.body))
        names.update(_locals_of(statement.otherwise))
    return names


def _emit_function(fn):
    locals_ = _locals_of(fn.body)
    arguments = ", ".join(
        f"{'mut ' if name in locals_ else ''}v_{name}: {TYPES[kind]}" for name, kind in fn.arguments
    )
    lines = [
        "#[inline]" if fn.result == Kind.EXPANSION else "#[inline(always)]",
        f"fn basis_{fn.name}<const W: usize>({arguments}) -> {TYPES[fn.result]} {{",
    ]
    for name, kind in locals_.items():
        if name not in dict(fn.arguments):
            lines.append(f"    let mut v_{name}: {TYPES[kind]};")
    lines.extend(_statements(fn.body))
    lines.append("}")
    return "\n".join(lines)


def _emit_kernel(fn):
    kernel = lower(fn)
    locals_ = _locals_of(kernel.body)
    arguments = ", ".join(
        f"{'mut ' if name in locals_ else ''}v_{name}: {TYPES[kind]}"
        for name, kind in kernel.arguments
    )
    lines = [
        "#[inline(always)]",
        f"fn basis_{fn.name}_emit<const W: usize>({arguments}, mut emit: impl FnMut(Term<W>, Complex64)) {{",
    ]
    for name, kind in locals_.items():
        if name not in dict(kernel.arguments):
            lines.append(f"    let mut v_{name}: {TYPES[kind]};")
    lines.extend(_statements(kernel.body))
    lines.append("}")
    return "\n".join(lines)


def emit_rust(algebra, *, basis_kind="Custom"):
    """Emit an algebra and its adapter to the shared propagation engine."""
    action = next(fn for fn in algebra.functions if fn.name == "conjugate")
    kernel, gate_values = hoist_gate_values(action, algebra=algebra)
    predicate = unchanged_fold(algebra)
    optimized = [optimize_function(fn, algebra=algebra) for fn in algebra.functions]
    functions = "\n\n".join(_emit_function(fn) for fn in optimized)
    functions += "\n\n" + "\n\n".join(
        _emit_kernel(kernel if fn.name == "conjugate" else fn)
        for fn in optimized
        if fn.result == Kind.EXPANSION
    )
    names = {fn.name for fn in algebra.functions}
    b = algebra.bits_per_unit
    bound = positions_per_weight(algebra)
    storage_bound = f"Some({bound})" if bound is not None else "None"
    facts = _GateFacts(algebra, action)
    mask_shapes = {
        name: shape
        for name, value in gate_values
        if value.kind == Kind.BITS and (shape := facts.space(value)) is not None
    }
    gate_fields = "\n".join(
        f"    {name}: {'[u64; W]' if name in mask_shapes else TYPES[value.kind]},"
        for name, value in gate_values
    )
    prepared_values = "\n".join(
        f"            {name}: "
        + (f"({_expression(value)}).words" if name in mask_shapes else _expression(value))
        + ","
        for name, value in gate_values
    )
    arguments = []
    for name, _ in gate_values:
        if name in mask_shapes:
            scale, offset = mask_shapes[name]
            width = (
                "ctx.term.bits.n_bits"
                if (scale, offset) == (b, 0)
                else f"(({scale} * ctx.term.n_units + ({offset})) as usize)"
            )
            arguments.append(f", Mask {{ words: ctx.{name}, n_bits: {width} }}")
        else:
            arguments.append(f", ctx.{name}")
    gate_args = "".join(arguments)
    self_name, generator_name, angle_name = (name for name, _ in action.arguments[:3])
    phased = len(action.arguments) == 4
    phase_field = "    generator_phase: Complex64," if phased else ""
    phase_bind = f"let v_{action.arguments[3][0]} = generator_phase;" if phased else ""
    phase_init = "generator_phase," if phased else ""
    phase_arg = ", ctx.generator_phase" if phased else ""
    prepare_header = "fn prepare_action(g: &BasisString<W>, n: usize, theta: f64, n_terms: usize) -> Self::GenContext {"
    if phased:
        prepare_header += "\n        Self::prepare_phased_action(g,n,theta,n_terms,Complex64::new(1.0,0.0))\n    }\n    fn prepare_phased_action(g: &BasisString<W>, n: usize, theta: f64, n_terms: usize, generator_phase: Complex64) -> Self::GenContext {"
    fold = "None"
    selected = ""
    if predicate is not None:
        functions += "\n\n" + _emit_kernel(
            Function(
                "selected_conjugate",
                kernel.arguments,
                kernel.result,
                kernel.body[0].otherwise + kernel.body[1:],
            )
        )
        condition = _expression(predicate)
        mask = linear_mask(algebra, predicate, _expression)
        construction = (
            f"let mut mask = {mask};"
            if mask is not None
            else f"""
            let mut mask = [0u64; W];
            for bit in 0..n * {b} {{
                v_{self_name}.bits.words[bit / 64] = 1u64 << (bit % 64);
                if !({condition}) {{ mask[bit / 64] |= 1u64 << (bit % 64); }}
                v_{self_name}.bits.words[bit / 64] = 0;
            }}
            let mut mask = Mask::new(mask, n * {b});
        """
        )
        fold = f"""if n_terms >= n * {b} * 2 && {condition} {{
            {construction}
            let parity = mask.count() as usize > n * {b} / 2;
            if parity {{ mask = mask.invert(); }}
            Some(LinearFold::z2(BasisString::from_words(mask.words), parity))
        }} else {{ None }}"""
        selected = f"""
    #[inline(always)]
    fn selected_action(ctx: &Self::GenContext, t: &BasisString<W>,
                       mut emit: impl FnMut(BasisString<W>, Complex64)) {{
        basis_selected_conjugate_emit(row_term(t, ctx),
            ctx.term, ctx.angle{phase_arg}{gate_args}, |term, factor| {{
                emit(BasisString::from_words(term.bits.words), factor);
            }});
    }}
"""
    hooks = ""
    if "noise" in names:
        hooks += """
    const HAS_NOISE_ACTION: bool = true;
    #[inline(always)]
    fn noise_action(ctx: &Self::GenContext, t: &BasisString<W>,
                    mut emit: impl FnMut(BasisString<W>, Complex64)) {
        basis_noise_emit(row_term(t, ctx), ctx.angle, |term, factor| {
            emit(BasisString::from_words(term.bits.words), factor);
        });
    }
"""
    for name, constant, cast_type in (
        ("keep", "HAS_KEEP", "i64"),
        ("noise_key", "HAS_NOISE_KEY", "i64"),
    ):
        if name in names:
            hooks += f"""
    const {constant}: bool = true;
    #[inline(always)]
    fn {name}(t: &BasisString<W>, n: usize) -> {cast_type} {{
        basis_{name}(make_term(*t.words(), n)) as {cast_type}
    }}
"""
    state_width = next(
        (fn.body[0].value.value for fn in algebra.functions if fn.name == "__state_bits_per_unit"),
        1,
    )
    state_hook = (
        f"    const STATE_BITS_PER_UNIT: usize = {state_width};\n" if state_width != 1 else ""
    )
    state_count = "n" if state_width == 1 else f"n * {state_width}"
    code = f"""// Generated by propaq.compiler. Algebra {algebra.digest[:16]}.
#![allow(unused, non_snake_case, clippy::all)]
use num_complex::Complex64;
use propaq_core::algebra::action::{{self, Mask, Term, Expansion}};
use propaq_core::algebra::basis::{{Basis, BasisKind, RotationKernel, NoRotation}};
use propaq_core::algebra::fold::LinearFold;
use propaq_core::algebra::strings::BasisString;

{functions}

#[inline(always)]
fn make_term<const W: usize>(words: [u64; W], n: usize) -> Term<W> {{
    Term {{ bits: Mask::new(words, n * {b}), n_units: n as i64 }}
}}

#[inline(always)]
fn row_term<const W: usize>(key: &BasisString<W>, ctx: &ActionContext<W>) -> Term<W> {{
    Term {{ bits: Mask {{ words: *key.words(), n_bits: ctx.term.bits.n_bits }}, n_units: ctx.term.n_units }}
}}

pub struct Compiled;
pub struct ActionContext<const W: usize> {{
    generator: BasisString<W>,
    term: Term<W>,
    angle: f64,
{phase_field}
    fold: Option<LinearFold<W>>,
{gate_fields}
}}

impl<const W: usize> Basis<W> for Compiled {{
    const BITS_PER_UNIT: usize = {b};
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = {storage_bound};
    const KIND: BasisKind = BasisKind::{basis_kind};
    const HAS_GENERATOR_PHASE: bool = {str(phased).lower()};
{state_hook}    #[inline(always)]
    fn canonical_key(t: &BasisString<W>, n: usize) -> BasisString<W> {{
        BasisString::from_words(Mask::new(*t.words(), n * {b}).words)
    }}
    type GenContext = ActionContext<W>;
    type Rotation = NoRotation<ActionContext<W>>;

    {prepare_header}
        {phase_bind}
        let mut v_{self_name} = make_term([0; W], n);
        let v_{generator_name} = make_term(*g.words(), n);
        let v_{angle_name} = theta;
        let fold = {fold};
        ActionContext {{
            generator: *g,
            term: v_{generator_name},
            angle: theta,
            {phase_init}
            fold,
{prepared_values}
        }}
    }}
    fn action_fold(ctx: &Self::GenContext) -> Option<&LinearFold<W>> {{ ctx.fold.as_ref() }}
    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {{ &ctx.generator }}

    #[inline(always)]
    fn weight(t: &BasisString<W>, n: usize) -> u32 {{
        basis_weight(make_term(*t.words(), n)) as u32
    }}
    #[inline(always)]
    fn trace(t: &BasisString<W>, n: usize, state: &[u64]) -> f64 {{
        Self::overlap(t, n, state).re
    }}
    #[inline(always)]
    fn overlap(t: &BasisString<W>, n: usize, state: &[u64]) -> Complex64 {{
        let mut words = [0; W];
        let len = state.len().min(W);
        words[..len].copy_from_slice(&state[..len]);
        basis_overlap(make_term(*t.words(), n), Mask::new(words, {state_count}))
    }}
    #[inline(always)]
    fn action(ctx: &Self::GenContext, t: &BasisString<W>,
              mut emit: impl FnMut(BasisString<W>, Complex64)) {{
        basis_conjugate_emit(row_term(t, ctx),
            ctx.term, ctx.angle{phase_arg}{gate_args}, |term, factor| {{
                emit(BasisString::from_words(term.bits.words), factor);
            }});
    }}
{selected}
{hooks}
}}
"""
    rotation = analyze_rotation(algebra)
    return code + (_emit_rotation(algebra, rotation) if rotation else "")


def _emit_rotation(algebra, rotation):
    sign, values = hoist_gate_values(rotation.sign, algebra=algebra)
    fields = "\n".join(f"        {name}: {TYPES[value.kind]}," for name, value in values)
    prepared = "\n".join(f"                {name}: {_expression(value)}," for name, value in values)
    arguments = "".join(f", ctx.{name}" for name, _ in values)
    source, generator = (name for name, _ in rotation.sign.arguments)
    functions = (
        _emit_function(sign)
        + "\n"
        + _emit_function(optimize_function(rotation.guard, algebra=algebra))
    )
    return f"""
pub mod rotation_specialization {{
    use super::*;

{functions}

    pub struct Rotation;
    pub struct Context<const W: usize> {{
        inner: ActionContext<W>,
        sign: f64,
{fields}
    }}

    impl<const W: usize> Basis<W> for Rotation {{
        const BITS_PER_UNIT: usize = <Compiled as Basis<W>>::BITS_PER_UNIT;
        const MAX_POSITIONS_PER_WEIGHT: Option<usize> = <Compiled as Basis<W>>::MAX_POSITIONS_PER_WEIGHT;
        const KIND: BasisKind = <Compiled as Basis<W>>::KIND;
        const STATE_BITS_PER_UNIT: usize = <Compiled as Basis<W>>::STATE_BITS_PER_UNIT;
        const HAS_KEEP: bool = <Compiled as Basis<W>>::HAS_KEEP;
        const HAS_NOISE_KEY: bool = <Compiled as Basis<W>>::HAS_NOISE_KEY;
        const HAS_NOISE_ACTION: bool = <Compiled as Basis<W>>::HAS_NOISE_ACTION;
        type GenContext = Context<W>;
        type Rotation = Self;

        fn canonical_key(t: &BasisString<W>, n: usize) -> BasisString<W> {{
            Compiled::canonical_key(t, n)
        }}


        fn prepare_action(g: &BasisString<W>, n: usize, theta: f64, count: usize) -> Self::GenContext {{
            let mut ctx = Self::make_sized_gen_context(g, 1.0, n);
            ctx.inner = Compiled::prepare_action(g, n, theta, count);
            ctx
        }}

        fn generator(ctx: &Self::GenContext) -> &BasisString<W> {{ &ctx.inner.generator }}








        #[inline(always)]
        fn weight(t: &BasisString<W>, n: usize) -> u32 {{ Compiled::weight(t, n) }}
        fn trace(t: &BasisString<W>, n: usize, state: &[u64]) -> f64 {{ Compiled::trace(t, n, state) }}
        fn overlap(t: &BasisString<W>, n: usize, state: &[u64]) -> Complex64 {{ Compiled::overlap(t, n, state) }}
        fn keep(t: &BasisString<W>, n: usize) -> i64 {{ Compiled::keep(t, n) }}
        fn noise_key(t: &BasisString<W>, n: usize) -> i64 {{ Compiled::noise_key(t, n) }}
        fn noise_action(ctx: &Self::GenContext, t: &BasisString<W>, emit: impl FnMut(BasisString<W>, Complex64)) {{
            Compiled::noise_action(&ctx.inner, t, emit)
        }}
    }}
    impl<const W: usize> RotationKernel<W> for Rotation {{
        type Context = Context<W>;
        const SUPPORTS_FRAME: bool = {str(algebra.clifford_frame).lower()};

        fn make_signed_gen_context(g: &BasisString<W>, sign: f64) -> Self::Context {{
            Self::make_sized_gen_context(g, sign, W * 64 / {algebra.bits_per_unit})
        }}
        fn make_sized_gen_context(g: &BasisString<W>, sign: f64, n: usize) -> Self::Context {{
            let v_{source} = make_term([0; W], n);
            let v_{generator} = make_term(*g.words(), n);
            Context {{
                inner: Compiled::prepare_action(g, n, 0.0, usize::MAX),
                sign,
{prepared}
            }}
        }}
        #[inline(always)]
        fn anticommutes(ctx: &Self::Context, t: &BasisString<W>) -> bool {{
            !basis_rotation_unchanged(row_term(t, &ctx.inner), ctx.inner.term)
        }}
        fn fold_generator(ctx: &Self::Context) -> &BasisString<W> {{ &ctx.inner.generator }}

        #[inline(always)]
        fn product(ctx: &Self::Context, t: &BasisString<W>) -> (BasisString<W>, Complex64) {{
            let mut result = (BasisString::zero(), Complex64::new(0.0, 0.0));
            basis_product_emit(ctx.inner.term, row_term(t, &ctx.inner), |term, factor| {{
                result = (BasisString::from_words(term.bits.words), factor * ctx.sign);
            }});
            result
        }}
        #[inline(always)]
        fn action_product(ctx: &Self::Context, t: &BasisString<W>) -> (BasisString<W>, Complex64) {{
            let sign = basis_rotation_sign(row_term(t, &ctx.inner), ctx.inner.term{arguments}) as f64;
            let key = BasisString::from_words(std::array::from_fn(|i| t.words()[i] ^ ctx.inner.generator.words()[i]));
            (key, Complex64::new(0.0, -sign * ctx.sign))
        }}
        fn linear_fold(ctx: &Self::Context) -> Option<LinearFold<W>> {{ ctx.inner.fold.clone() }}
    }}

}}
pub use rotation_specialization::Rotation;
"""
