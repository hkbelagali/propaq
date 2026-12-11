//! Runtime ABI for basis programs compiled outside the Rust engine.

use std::ffi::c_void;

use num_complex::Complex64;

use super::basis::{Basis, BasisKind, NoRotation};
use super::fold::LinearFold;
use super::scalar::Scalar;
use super::strings::BasisString;

pub type ScalarId = u64;
pub type ExpansionId = u64;

fn numeric_mul(lhs: Complex64, rhs: Complex64) -> Complex64 {
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    if lhs == zero || rhs == zero {
        return zero;
    }
    if lhs == one {
        return rhs;
    }
    if rhs == one {
        return lhs;
    }
    if lhs.im == 0.0 && rhs.im == 0.0 {
        Complex64::new(lhs.re * rhs.re, 0.0)
    } else if lhs.im == 0.0 {
        Complex64::new(lhs.re * rhs.re, lhs.re * rhs.im)
    } else if rhs.im == 0.0 {
        Complex64::new(lhs.re * rhs.re, lhs.im * rhs.re)
    } else {
        lhs * rhs
    }
}

fn numeric_powi(mut value: Complex64, exponent: i64) -> Complex64 {
    let mut power = exponent.unsigned_abs();
    if exponent < 0 {
        value = Complex64::new(1.0, 0.0) / value;
    }
    let mut result = Complex64::new(1.0, 0.0);
    while power != 0 {
        if power & 1 != 0 {
            result = numeric_mul(result, value);
        }
        power >>= 1;
        if power != 0 {
            value = numeric_mul(value, value);
        }
    }
    result
}

pub type ScalarConstantFn = unsafe extern "C" fn(*mut c_void, f64, f64) -> ScalarId;
pub type ScalarParameterFn = unsafe extern "C" fn(*mut c_void, u64) -> ScalarId;
pub type ScalarBinaryFn = unsafe extern "C" fn(*mut c_void, ScalarId, ScalarId) -> ScalarId;
pub type ScalarUnaryFn = unsafe extern "C" fn(*mut c_void, ScalarId) -> ScalarId;
pub type ScalarPowFn = unsafe extern "C" fn(*mut c_void, ScalarId, i64) -> ScalarId;
pub type ScalarComponentFn = unsafe extern "C" fn(*mut c_void, ScalarId, u32) -> f64;
pub type ScalarPartFn = unsafe extern "C" fn(*mut c_void, ScalarId) -> ScalarId;
pub type RuntimeFailFn = unsafe extern "C" fn(*mut c_void, u32);

pub type ProductCallback =
    unsafe extern "C" fn(*const u64, *const u64, *const RuntimeApi, *mut c_void) -> ExpansionId;
pub type AdjointCallback =
    unsafe extern "C" fn(*const u64, *const RuntimeApi, *mut c_void) -> ExpansionId;

pub type ExpansionEmptyFn = unsafe extern "C" fn(*mut c_void) -> ExpansionId;
pub type ExpansionSingleFn = unsafe extern "C" fn(*mut c_void, *const u64, ScalarId) -> ExpansionId;
pub type ExpansionAddFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, ExpansionId) -> ExpansionId;
pub type ExpansionScaleFn = unsafe extern "C" fn(*mut c_void, ExpansionId, ScalarId) -> ExpansionId;
pub type ExpansionProductFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, ExpansionId, ProductCallback) -> ExpansionId;
pub type ExpansionAdjointFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, AdjointCallback) -> ExpansionId;
pub type EmitExpansionFn = unsafe extern "C" fn(*mut c_void, usize, ExpansionId) -> i32;

/// Stable vtable used by LLVM-generated functions to access the per-call arena.
/// Keep the field order in sync with the compiler's LLVM ABI declarations.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RuntimeApi {
    pub scalar_constant: ScalarConstantFn,
    pub scalar_parameter: ScalarParameterFn,
    pub scalar_add: ScalarBinaryFn,
    pub scalar_mul: ScalarBinaryFn,
    pub scalar_div: ScalarBinaryFn,
    pub scalar_conj: ScalarUnaryFn,
    pub scalar_sin: ScalarUnaryFn,
    pub scalar_cos: ScalarUnaryFn,
    pub scalar_sqrt: ScalarUnaryFn,
    pub scalar_powi: ScalarPowFn,
    pub scalar_component: ScalarComponentFn,
    pub expansion_empty: ExpansionEmptyFn,
    pub expansion_single: ExpansionSingleFn,
    pub expansion_add: ExpansionAddFn,
    pub expansion_scale: ExpansionScaleFn,
    pub expansion_product: ExpansionProductFn,
    pub expansion_adjoint: ExpansionAdjointFn,
    pub emit_expansion: EmitExpansionFn,
    pub scalar_real_part: ScalarPartFn,
    pub scalar_imag_part: ScalarPartFn,
    pub fail: RuntimeFailFn,
}

#[derive(Clone)]
pub enum RuntimeScalar {
    Numeric(Complex64),
    Symbolic(Scalar),
}

impl RuntimeScalar {
    pub fn to_scalar(&self) -> Scalar {
        match self {
            Self::Numeric(value) => Scalar::constant(*value),
            Self::Symbolic(value) => value.clone(),
        }
    }

    pub fn numeric_value(&self) -> Option<Complex64> {
        match self {
            Self::Numeric(value) => Some(*value),
            Self::Symbolic(value) => value.value(),
        }
    }

    fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Numeric(a), Self::Numeric(b)) => Self::Numeric(*a + *b),
            _ => Self::Symbolic(self.to_scalar() + rhs.to_scalar()),
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Numeric(a), Self::Numeric(b)) => Self::Numeric(numeric_mul(*a, *b)),
            _ => Self::Symbolic(self.to_scalar() * rhs.to_scalar()),
        }
    }

    fn div(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Numeric(a), Self::Numeric(b)) => Self::Numeric(*a / *b),
            _ => Self::Symbolic(self.to_scalar() / rhs.to_scalar()),
        }
    }

    fn unary(&self, op: u32) -> Self {
        match self {
            Self::Numeric(value) => Self::Numeric(match op {
                0 => value.conj(),
                1 => value.sin(),
                2 => value.cos(),
                3 => Complex64::new(
                    value.re.sqrt(),
                    if value.im == 0.0 { 0.0 } else { f64::NAN },
                ),
                _ => return Self::Numeric(Complex64::new(f64::NAN, f64::NAN)),
            }),
            Self::Symbolic(value) => Self::Symbolic(match op {
                0 => value.clone().conj(),
                1 => value.clone().sin(),
                2 => value.clone().cos(),
                3 => value.clone().sqrt(),
                _ => return Self::Numeric(Complex64::new(f64::NAN, f64::NAN)),
            }),
        }
    }

    fn powi(&self, exponent: i64) -> Self {
        match self {
            Self::Numeric(value) => Self::Numeric(numeric_powi(*value, exponent)),
            Self::Symbolic(value) => Self::Symbolic(value.clone().powi(exponent)),
        }
    }

    fn component(&self, component: u32) -> f64 {
        let value = match self {
            Self::Numeric(value) => *value,
            Self::Symbolic(value) => match value.value() {
                Some(value) => value,
                None => return f64::NAN,
            },
        };
        match component {
            0 => value.re,
            1 => value.im,
            _ => f64::NAN,
        }
    }

    fn real_part(&self) -> Self {
        match self {
            Self::Numeric(value) => Self::Numeric(Complex64::new(value.re, 0.0)),
            Self::Symbolic(value) => Self::Symbolic(value.clone().real_part()),
        }
    }

    fn imag_part(&self) -> Self {
        match self {
            Self::Numeric(value) => Self::Numeric(Complex64::new(value.im, 0.0)),
            Self::Symbolic(value) => Self::Symbolic(value.clone().imag_part()),
        }
    }
}

#[derive(Clone)]
pub struct RuntimeTerm {
    pub key: Vec<u64>,
    pub factor: RuntimeScalar,
}

pub type RuntimeExpansion = Vec<RuntimeTerm>;

/// Per-batch context passed opaquely to the RuntimeApi callbacks.
pub struct RuntimeArena {
    word_count: usize,
    row_count: usize,
    scalars: Vec<RuntimeScalar>,
    expansions: Vec<RuntimeExpansion>,
    emitted: Vec<RuntimeTermWithRow>,
    failed: bool,
}

#[derive(Clone)]
pub struct RuntimeTermWithRow {
    pub row: usize,
    pub term: RuntimeTerm,
}

impl RuntimeArena {
    pub fn new(word_count: usize, row_count: usize, angle: RuntimeScalar) -> Self {
        RuntimeArena {
            word_count,
            row_count,
            scalars: vec![angle],
            expansions: Vec::new(),
            emitted: Vec::new(),
            failed: false,
        }
    }

    pub fn empty(word_count: usize, row_count: usize) -> Self {
        RuntimeArena {
            word_count,
            row_count,
            scalars: Vec::new(),
            expansions: Vec::new(),
            emitted: Vec::new(),
            failed: false,
        }
    }

    pub fn reset(&mut self, word_count: usize, row_count: usize, angle: RuntimeScalar) {
        self.word_count = word_count;
        self.row_count = row_count;
        self.scalars.clear();
        self.scalars.push(angle);
        self.expansions.clear();
        self.emitted.clear();
        self.failed = false;
    }

    pub fn angle_id(&self) -> ScalarId {
        0
    }

    pub fn take_emitted(&mut self) -> Vec<RuntimeTermWithRow> {
        std::mem::take(&mut self.emitted)
    }

    pub fn drain_emitted_into(&mut self, output: &mut Vec<RuntimeTermWithRow>) {
        output.clear();
        output.append(&mut self.emitted);
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    fn scalar(&self, id: ScalarId) -> Option<&RuntimeScalar> {
        self.scalars.get(usize::try_from(id).ok()?)
    }

    fn expansion(&self, id: ExpansionId) -> Option<&RuntimeExpansion> {
        self.expansions.get(usize::try_from(id).ok()?)
    }

    fn reset_row(&mut self) {
        self.scalars.truncate(1);
        self.expansions.clear();
    }
}

unsafe fn runtime_context<'a>(context: *mut c_void) -> Option<&'a mut RuntimeArena> {
    // SAFETY: generated code receives this pointer only from the current call.
    unsafe { context.cast::<RuntimeArena>().as_mut() }
}

fn push_scalar(context: &mut RuntimeArena, scalar: RuntimeScalar) -> ScalarId {
    let id = context.scalars.len() as u64;
    context.scalars.push(scalar);
    id
}

fn push_expansion(context: &mut RuntimeArena, expansion: RuntimeExpansion) -> ExpansionId {
    let id = context.expansions.len() as u64;
    context.expansions.push(expansion);
    id
}

unsafe extern "C" fn api_scalar_constant(context: *mut c_void, re: f64, im: f64) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_scalar(context, RuntimeScalar::Numeric(Complex64::new(re, im)))
}

unsafe extern "C" fn api_scalar_parameter(context: *mut c_void, index: u64) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let Ok(index) = usize::try_from(index) else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    push_scalar(context, RuntimeScalar::Symbolic(Scalar::parameter(index)))
}

unsafe extern "C" fn api_scalar_add(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
) -> ScalarId {
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::add)
}

unsafe extern "C" fn api_scalar_mul(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
) -> ScalarId {
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::mul)
}

unsafe extern "C" fn api_scalar_div(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
) -> ScalarId {
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::div)
}

fn api_scalar_binary(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
    op: fn(&RuntimeScalar, &RuntimeScalar) -> RuntimeScalar,
) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let (Some(lhs), Some(rhs)) = (context.scalar(lhs).cloned(), context.scalar(rhs).cloned())
    else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    push_scalar(context, op(&lhs, &rhs))
}

unsafe extern "C" fn api_scalar_conj(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_unary(context, value, 0)
}
unsafe extern "C" fn api_scalar_sin(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_unary(context, value, 1)
}
unsafe extern "C" fn api_scalar_cos(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_unary(context, value, 2)
}
unsafe extern "C" fn api_scalar_sqrt(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_unary(context, value, 3)
}

fn api_scalar_unary(context: *mut c_void, value: ScalarId, op: u32) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let Some(value) = context.scalar(value).cloned() else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    push_scalar(context, value.unary(op))
}

unsafe extern "C" fn api_scalar_powi(
    context: *mut c_void,
    value: ScalarId,
    exponent: i64,
) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let Some(value) = context.scalar(value).cloned() else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    push_scalar(context, value.powi(exponent))
}

unsafe extern "C" fn api_scalar_component(
    context: *mut c_void,
    value: ScalarId,
    component: u32,
) -> f64 {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return f64::NAN;
    };
    context
        .scalar(value)
        .map_or(f64::NAN, |value| value.component(component))
}

unsafe extern "C" fn api_scalar_real_part(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_part(context, value, true)
}
unsafe extern "C" fn api_scalar_imag_part(context: *mut c_void, value: ScalarId) -> ScalarId {
    api_scalar_part(context, value, false)
}

fn api_scalar_part(context: *mut c_void, value: ScalarId, real: bool) -> ScalarId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let Some(value) = context.scalar(value).cloned() else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    push_scalar(
        context,
        if real {
            value.real_part()
        } else {
            value.imag_part()
        },
    )
}

unsafe extern "C" fn api_expansion_empty(context: *mut c_void) -> ExpansionId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_expansion(context, Vec::new())
}

unsafe extern "C" fn api_expansion_single(
    context: *mut c_void,
    key: *const u64,
    scalar: ScalarId,
) -> ExpansionId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    if key.is_null() || context.scalar(scalar).is_none() {
        context.failed = true;
        return INVALID_HANDLE;
    }
    // SAFETY: the generated program supplies one key of `word_count` words.
    let key = unsafe { std::slice::from_raw_parts(key, context.word_count) }.to_vec();
    push_expansion(
        context,
        vec![RuntimeTerm {
            key,
            factor: context.scalars[scalar as usize].clone(),
        }],
    )
}

unsafe extern "C" fn api_expansion_add(
    context: *mut c_void,
    lhs: ExpansionId,
    rhs: ExpansionId,
) -> ExpansionId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let (Some(mut lhs), Some(rhs)) = (
        context.expansion(lhs).cloned(),
        context.expansion(rhs).cloned(),
    ) else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    lhs.extend(rhs);
    push_expansion(context, lhs)
}

unsafe extern "C" fn api_expansion_scale(
    context: *mut c_void,
    expansion: ExpansionId,
    scalar: ScalarId,
) -> ExpansionId {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let (Some(mut expansion), Some(scalar)) = (
        context.expansion(expansion).cloned(),
        context.scalar(scalar).cloned(),
    ) else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    for term in &mut expansion {
        term.factor = scalar.mul(&term.factor);
    }
    push_expansion(context, expansion)
}

unsafe extern "C" fn api_expansion_product(
    context: *mut c_void,
    lhs: ExpansionId,
    rhs: ExpansionId,
    callback: ProductCallback,
) -> ExpansionId {
    let Some((lhs, rhs)) = unsafe { runtime_context(context) }
        .and_then(|c| Some((c.expansion(lhs)?.clone(), c.expansion(rhs)?.clone())))
    else {
        if let Some(context) = unsafe { runtime_context(context) } {
            context.failed = true;
        }
        return INVALID_HANDLE;
    };
    let mut result = Vec::new();
    for left in &lhs {
        for right in &rhs {
            // SAFETY: key storage and context remain valid for the callback.
            let expansion = unsafe {
                callback(
                    left.key.as_ptr(),
                    right.key.as_ptr(),
                    runtime_api(),
                    context,
                )
            };
            let Some(context_ref) = (unsafe { runtime_context(context) }) else {
                return INVALID_HANDLE;
            };
            let Some(mut product) = context_ref.expansion(expansion).cloned() else {
                context_ref.failed = true;
                return INVALID_HANDLE;
            };
            for term in &mut product {
                term.factor = left.factor.mul(&right.factor).mul(&term.factor);
            }
            result.extend(product);
        }
    }
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_expansion(context, result)
}

unsafe extern "C" fn api_expansion_adjoint(
    context: *mut c_void,
    expansion: ExpansionId,
    callback: AdjointCallback,
) -> ExpansionId {
    let Some(expansion) =
        unsafe { runtime_context(context) }.and_then(|c| Some(c.expansion(expansion)?.clone()))
    else {
        if let Some(context) = unsafe { runtime_context(context) } {
            context.failed = true;
        }
        return INVALID_HANDLE;
    };
    let mut result = Vec::new();
    for term in &expansion {
        // SAFETY: the key storage and context remain valid for the callback.
        let adjoint = unsafe { callback(term.key.as_ptr(), runtime_api(), context) };
        let Some(context_ref) = (unsafe { runtime_context(context) }) else {
            return INVALID_HANDLE;
        };
        let Some(mut adjoint_terms) = context_ref.expansion(adjoint).cloned() else {
            context_ref.failed = true;
            return INVALID_HANDLE;
        };
        for value in &mut adjoint_terms {
            value.factor = term.factor.unary(0).mul(&value.factor);
        }
        result.extend(adjoint_terms);
    }
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_expansion(context, result)
}

unsafe extern "C" fn api_emit_expansion(
    context: *mut c_void,
    row: usize,
    expansion: ExpansionId,
) -> i32 {
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return -1;
    };
    if row >= context.row_count {
        context.failed = true;
        return -1;
    }
    let Some(expansion) = context.expansion(expansion).cloned() else {
        context.failed = true;
        return -1;
    };
    context.emitted.extend(
        expansion
            .into_iter()
            .map(|term| RuntimeTermWithRow { row, term }),
    );
    context.reset_row();
    0
}

unsafe extern "C" fn api_fail(context: *mut c_void, _code: u32) {
    if let Some(context) = unsafe { runtime_context(context) } {
        context.failed = true;
    }
}

static RUNTIME_API: RuntimeApi = RuntimeApi {
    scalar_constant: api_scalar_constant,
    scalar_parameter: api_scalar_parameter,
    scalar_add: api_scalar_add,
    scalar_mul: api_scalar_mul,
    scalar_div: api_scalar_div,
    scalar_conj: api_scalar_conj,
    scalar_sin: api_scalar_sin,
    scalar_cos: api_scalar_cos,
    scalar_sqrt: api_scalar_sqrt,
    scalar_powi: api_scalar_powi,
    scalar_component: api_scalar_component,
    scalar_real_part: api_scalar_real_part,
    scalar_imag_part: api_scalar_imag_part,
    fail: api_fail,
    expansion_empty: api_expansion_empty,
    expansion_single: api_expansion_single,
    expansion_add: api_expansion_add,
    expansion_scale: api_expansion_scale,
    expansion_product: api_expansion_product,
    expansion_adjoint: api_expansion_adjoint,
    emit_expansion: api_emit_expansion,
};

pub fn runtime_api() -> &'static RuntimeApi {
    &RUNTIME_API
}

pub const ACTION_ROTATION: u32 = 0;
pub const ACTION_NOISE: u32 = 1;
pub const ACTION_PRODUCT: u32 = 2;
pub const ACTION_ADJOINT: u32 = 3;
pub const INVALID_HANDLE: u64 = u64::MAX;

pub const FLAG_HAS_ACTION: u64 = 1 << 0;
pub const FLAG_HAS_GENERATOR_PHASE: u64 = 1 << 1;
pub const FLAG_HAS_SYMBOLIC_ACTION: u64 = 1 << 2;
pub const FLAG_HAS_NOISE_ACTION: u64 = 1 << 3;
pub const FLAG_HAS_KEEP: u64 = 1 << 4;
pub const FLAG_HAS_NOISE_KEY: u64 = 1 << 5;
pub const FLAG_SUPPORTS_FRAME: u64 = 1 << 6;
pub const FLAG_HAS_PRODUCT: u64 = 1 << 7;
pub const FLAG_HAS_ADJOINT: u64 = 1 << 8;
pub const FLAG_BINARY_ROTATION: u64 = 1 << 9;

pub type DynamicActionFn = unsafe extern "C" fn(
    *const u64,
    usize,
    *const u64,
    ScalarId,
    f64,
    f64,
    u32,
    *const RuntimeApi,
    *mut c_void,
) -> i32;

/// Original fixed-width numeric action ABI, retained as a fast path.
pub type FixedActionFn =
    unsafe extern "C" fn(*const u64, usize, *const u64, f64, *mut u64, *mut f64, *mut u32) -> i32;

pub type WeightQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut u32) -> i32;
pub type IntegerQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut i64) -> i32;
pub type OverlapQueryFn = unsafe extern "C" fn(
    *const u64,
    usize,
    usize,
    *const u64,
    usize,
    *const RuntimeApi,
    *mut c_void,
    *mut f64,
) -> i32;
pub type CanonicalQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut u64) -> i32;
pub type FoldFn = unsafe extern "C" fn(*const u64, *const RuntimeApi, *mut c_void, *mut u64) -> i32;

/// Public construction data for one compiled basis and one unit count.
pub struct CompiledBasisSpec {
    pub basis_name: String,
    pub file_identity: String,
    pub source_hash: [u8; 32],
    pub kind: BasisKind,
    pub n_units: usize,
    pub bits_per_unit: usize,
    pub state_bits_per_unit: usize,
    pub word_count: usize,
    pub max_positions_per_weight: Option<usize>,
    pub flags: u64,
    pub dynamic_action: Option<usize>,
    pub symbolic_action: Option<usize>,
    pub fixed_action: Option<usize>,
    pub max_fixed_branches: usize,
    pub weight: Option<usize>,
    pub overlap: Option<usize>,
    pub canonical: Option<usize>,
    pub keep: Option<usize>,
    pub noise_key: Option<usize>,
    pub fold: Option<usize>,
}

/// Per-run immutable function table for a compiled basis.
pub struct CompiledBasis {
    pub(crate) basis_name: String,
    pub(crate) file_identity: String,
    pub(crate) source_hash: [u8; 32],
    pub(crate) kind: BasisKind,
    pub(crate) n_units: usize,
    pub(crate) bits_per_unit: usize,
    pub(crate) state_bits_per_unit: usize,
    pub(crate) word_count: usize,
    pub(crate) max_positions_per_weight: Option<usize>,
    pub(crate) flags: u64,
    pub(crate) dynamic_action: Option<DynamicActionFn>,
    pub(crate) symbolic_action: Option<DynamicActionFn>,
    pub(crate) fixed_action: Option<FixedActionFn>,
    pub(crate) max_fixed_branches: usize,
    pub(crate) weight: Option<WeightQueryFn>,
    pub(crate) overlap: Option<OverlapQueryFn>,
    pub(crate) canonical: Option<CanonicalQueryFn>,
    pub(crate) keep: Option<IntegerQueryFn>,
    pub(crate) noise_key: Option<IntegerQueryFn>,
    pub(crate) fold: Option<FoldFn>,
}

impl CompiledBasis {
    /// Builds a per-run descriptor from compiler-owned machine-code addresses.
    ///
    /// # Safety
    ///
    /// Every non-null address must point to a live function with the matching
    /// ABI. The caller must retain all executable owners for the descriptor's
    /// full lifetime. The callbacks must obey the row and output layouts above.
    pub unsafe fn new(spec: CompiledBasisSpec) -> Self {
        // SAFETY: the caller guarantees that each provided address has its
        // corresponding function type and remains executable.
        unsafe {
            Self {
                basis_name: spec.basis_name,
                file_identity: spec.file_identity,
                source_hash: spec.source_hash,
                kind: spec.kind,
                n_units: spec.n_units,
                bits_per_unit: spec.bits_per_unit,
                state_bits_per_unit: spec.state_bits_per_unit,
                word_count: spec.word_count,
                max_positions_per_weight: spec.max_positions_per_weight,
                flags: spec.flags,
                dynamic_action: spec.dynamic_action.map(|p| std::mem::transmute(p)),
                symbolic_action: spec.symbolic_action.map(|p| std::mem::transmute(p)),
                fixed_action: spec.fixed_action.map(|p| std::mem::transmute(p)),
                max_fixed_branches: spec.max_fixed_branches,
                weight: spec.weight.map(|p| std::mem::transmute(p)),
                overlap: spec.overlap.map(|p| std::mem::transmute(p)),
                canonical: spec.canonical.map(|p| std::mem::transmute(p)),
                keep: spec.keep.map(|p| std::mem::transmute(p)),
                noise_key: spec.noise_key.map(|p| std::mem::transmute(p)),
                fold: spec.fold.map(|p| std::mem::transmute(p)),
            }
        }
    }

    pub fn n_units(&self) -> usize {
        self.n_units
    }

    pub fn bits_per_unit(&self) -> usize {
        self.bits_per_unit
    }

    pub fn word_count(&self) -> usize {
        self.word_count
    }

    pub fn max_positions_per_weight(&self) -> Option<usize> {
        self.max_positions_per_weight
    }

    pub fn state_bits_per_unit(&self) -> usize {
        self.state_bits_per_unit
    }

    pub fn basis_name(&self) -> &str {
        &self.basis_name
    }

    pub fn file_identity(&self) -> &str {
        &self.file_identity
    }

    pub fn source_hash(&self) -> &[u8; 32] {
        &self.source_hash
    }

    pub fn kind(&self) -> BasisKind {
        self.kind
    }

    pub fn flags(&self) -> u64 {
        self.flags
    }

    pub fn has_flag(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn invoke_action(
        &self,
        keys: &[u64],
        rows: usize,
        generator: &[u64],
        angle: RuntimeScalar,
        phase: Complex64,
        kind: u32,
        symbolic: bool,
    ) -> Result<Vec<RuntimeTermWithRow>, &'static str> {
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        self.invoke_action_into(
            &mut arena, keys, rows, generator, angle, phase, kind, symbolic,
        )?;
        Ok(arena.take_emitted())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn invoke_action_into(
        &self,
        arena: &mut RuntimeArena,
        keys: &[u64],
        rows: usize,
        generator: &[u64],
        angle: RuntimeScalar,
        phase: Complex64,
        kind: u32,
        symbolic: bool,
    ) -> Result<(), &'static str> {
        let function = if symbolic {
            self.symbolic_action
                .ok_or("compiled basis has no symbolic action")?
        } else {
            self.dynamic_action
                .ok_or("compiled basis has no numeric action")?
        };
        if keys.len() != rows.saturating_mul(self.word_count) || generator.len() != self.word_count
        {
            return Err("compiled action input width mismatch");
        }
        arena.reset(self.word_count, rows, angle);
        // SAFETY: descriptor construction requires a live function with this
        // ABI; buffers and the arena match the validated descriptor width.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                generator.as_ptr(),
                arena.angle_id(),
                phase.re,
                phase.im,
                kind,
                runtime_api(),
                (arena as *mut RuntimeArena).cast(),
            )
        };
        if status != 0 || arena.failed() {
            return Err("compiled action returned failure or invalid arena output");
        }
        Ok(())
    }

    pub fn invoke_fixed_action(
        &self,
        keys: &[u64],
        rows: usize,
        generator: &[u64],
        angle: f64,
    ) -> Result<Vec<RuntimeTermWithRow>, &'static str> {
        let function = self
            .fixed_action
            .ok_or("compiled basis has no fixed numeric action")?;
        let branches = self.max_fixed_branches;
        if branches == 0
            || keys.len() != rows.saturating_mul(self.word_count)
            || generator.len() != self.word_count
        {
            return Err("compiled fixed action metadata mismatch");
        }
        let mut out_keys = vec![0u64; rows * branches * self.word_count];
        let mut factors = vec![0.0f64; rows * branches * 2];
        let mut counts = vec![0u32; rows];
        // SAFETY: constructor validates the function address and all buffers
        // have the sizes required by the fixed ABI.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                generator.as_ptr(),
                angle,
                out_keys.as_mut_ptr(),
                factors.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        };
        if status != 0 || counts.iter().any(|&count| count as usize > branches) {
            return Err("compiled fixed action returned invalid output");
        }
        let mut emitted = Vec::new();
        for (row, &count) in counts.iter().enumerate() {
            for branch in 0..count as usize {
                let slot = row * branches + branch;
                let re = factors[slot * 2];
                let im = factors[slot * 2 + 1];
                if re.is_nan() || im.is_nan() {
                    return Err("compiled fixed action returned NaN factor");
                }
                let key_start = slot * self.word_count;
                emitted.push(RuntimeTermWithRow {
                    row,
                    term: RuntimeTerm {
                        key: out_keys[key_start..key_start + self.word_count].to_vec(),
                        factor: RuntimeScalar::Numeric(Complex64::new(re, im)),
                    },
                });
            }
        }
        Ok(emitted)
    }

    pub fn action_fold<const W: usize>(
        &self,
        generator: &BasisString<W>,
    ) -> Result<Option<LinearFold<W>>, &'static str> {
        let Some(function) = self.fold else {
            return Ok(None);
        };
        if self.word_count != W {
            return Err("compiled fold width mismatch");
        }
        let mut mask = [0u64; W];
        let mut arena = RuntimeArena::empty(self.word_count, 0);
        // SAFETY: the fold function has the descriptor ABI and receives one
        // W-word generator and output mask. The arena is live for the call and
        // provides a valid context for guarded helper failures.
        let status = unsafe {
            function(
                generator.words().as_ptr(),
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                mask.as_mut_ptr(),
            )
        };
        if arena.failed() {
            return Err("compiled fold helper failed");
        }
        match status {
            0 => Ok(Some(LinearFold::z2(BasisString::from_words(mask), false))),
            1 => Ok(None),
            _ => Err("compiled fold returned failure"),
        }
    }

    pub fn weight_batch(&self, keys: &[u64], rows: usize) -> Result<Vec<u32>, &'static str> {
        let function = self.weight.ok_or("compiled basis has no weight query")?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0u32; rows];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: keys/output match the descriptor's batch layout.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                self.n_units,
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                output.as_mut_ptr(),
            )
        };
        if status != 0 || arena.failed() {
            Err("compiled weight query failed")
        } else {
            Ok(output)
        }
    }

    pub fn integer_query_batch(
        &self,
        keys: &[u64],
        rows: usize,
        noise_key: bool,
    ) -> Result<Vec<i64>, &'static str> {
        let function = if noise_key { self.noise_key } else { self.keep }.ok_or(if noise_key {
            "compiled basis has no noise_key query"
        } else {
            "compiled basis has no keep query"
        })?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0i64; rows];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: keys/output match the descriptor's batch layout.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                self.n_units,
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                output.as_mut_ptr(),
            )
        };
        if status != 0 || arena.failed() {
            Err("compiled integer query failed")
        } else {
            Ok(output)
        }
    }

    pub fn overlap_batch(
        &self,
        keys: &[u64],
        rows: usize,
        state: &[u64],
    ) -> Result<Vec<Complex64>, &'static str> {
        let function = self.overlap.ok_or("compiled basis has no overlap query")?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0.0f64; rows * 2];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: keys/output and state match the descriptor query ABI.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                self.n_units,
                state.as_ptr(),
                state.len(),
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                output.as_mut_ptr(),
            )
        };
        if status != 0 || arena.failed() {
            return Err("compiled overlap query failed");
        }
        Ok(output
            .chunks_exact(2)
            .map(|value| Complex64::new(value[0], value[1]))
            .collect())
    }

    pub fn canonical_batch(&self, keys: &[u64], rows: usize) -> Result<Vec<u64>, &'static str> {
        let function = self
            .canonical
            .ok_or("compiled basis has no canonical-key query")?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0u64; rows * self.word_count];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: keys/output match the descriptor's batch layout.
        let status = unsafe {
            function(
                keys.as_ptr(),
                rows,
                self.n_units,
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                output.as_mut_ptr(),
            )
        };
        if status != 0 || arena.failed() {
            Err("compiled canonical-key query failed")
        } else {
            Ok(output)
        }
    }

    fn validate_query_keys(&self, keys: &[u64], rows: usize) -> Result<(), &'static str> {
        if keys.len() != rows.saturating_mul(self.word_count) {
            Err("compiled query input width mismatch")
        } else {
            Ok(())
        }
    }
}

/// Static dispatch placeholder for a basis whose behavior comes from a
/// per-run [`CompiledBasis`] descriptor.
pub struct RuntimeBasis;

impl<const W: usize> Basis<W> for RuntimeBasis {
    const BITS_PER_UNIT: usize = 1;
    const KIND: BasisKind = BasisKind::Custom;
    const HAS_ACTION: bool = true;
    const HAS_GENERATOR_PHASE: bool = true;
    const HAS_SYMBOLIC_ACTION: bool = true;
    const HAS_NOISE_ACTION: bool = true;
    const HAS_NOISE_KEY: bool = true;
    const HAS_KEEP: bool = true;

    type GenContext = BasisString<W>;
    type Rotation = NoRotation<BasisString<W>>;

    fn prepare_action(
        generator: &BasisString<W>,
        _n_units: usize,
        _theta: f64,
        _n_terms: usize,
    ) -> Self::GenContext {
        *generator
    }

    fn prepare_phased_action(
        generator: &BasisString<W>,
        _n_units: usize,
        _theta: f64,
        _n_terms: usize,
        _phase: Complex64,
    ) -> Self::GenContext {
        *generator
    }

    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        ctx
    }

    fn action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("runtime actions are dispatched through CompiledBasis")
    }

    fn noise_action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("runtime noise actions are dispatched through CompiledBasis")
    }

    fn weight(_term: &BasisString<W>, _n_units: usize) -> u32 {
        unreachable!("runtime weight requires a CompiledBasis descriptor")
    }

    fn trace(_term: &BasisString<W>, _n_units: usize, _state: &[u64]) -> f64 {
        unreachable!("runtime overlap requires a CompiledBasis descriptor")
    }

    fn keep(_term: &BasisString<W>, _n_units: usize) -> i64 {
        unreachable!("runtime keep requires a CompiledBasis descriptor")
    }

    fn noise_key(_term: &BasisString<W>, _n_units: usize) -> i64 {
        unreachable!("runtime noise_key requires a CompiledBasis descriptor")
    }
}

#[cfg(test)]
mod tests {
    use super::{numeric_mul, numeric_powi, RuntimeScalar};
    use num_complex::Complex64;

    #[test]
    fn numeric_real_multiplication_preserves_zero_imaginary_component() {
        let product = numeric_mul(Complex64::new(f64::INFINITY, 0.0), Complex64::new(1.0, 0.0));
        assert_eq!(product.re, f64::INFINITY);
        assert_eq!(product.im, 0.0);
        assert_eq!(
            numeric_mul(Complex64::new(0.0, 0.0), Complex64::new(f64::INFINITY, 0.0),),
            Complex64::new(0.0, 0.0)
        );

        let scaled = numeric_mul(Complex64::new(f64::INFINITY, 0.0), Complex64::new(1.0, 2.0));
        assert_eq!(scaled.re, f64::INFINITY);
        assert_eq!(scaled.im, f64::INFINITY);
    }

    #[test]
    fn numeric_sqrt_matches_real_scalar_semantics() {
        let real = RuntimeScalar::Numeric(Complex64::new(-1.0, 0.0)).unary(3);
        let RuntimeScalar::Numeric(real) = real else {
            panic!("numeric sqrt became symbolic");
        };
        assert!(real.re.is_nan());
        assert_eq!(real.im, 0.0);

        let complex = RuntimeScalar::Numeric(Complex64::new(4.0, 1.0)).unary(3);
        let RuntimeScalar::Numeric(complex) = complex else {
            panic!("numeric sqrt became symbolic");
        };
        assert_eq!(complex.re, 2.0);
        assert!(complex.im.is_nan());
    }

    #[test]
    fn numeric_powi_preserves_full_i64_exponent() {
        let value = numeric_powi(Complex64::new(2.0, 0.0), 4_294_967_296);
        assert_eq!(value.re, f64::INFINITY);
        assert_eq!(value.im, 0.0);
    }
}
