//! Runtime ABI for basis programs compiled outside the Rust engine.

use std::ffi::c_void;

use num_complex::Complex64;
use smallvec::{smallvec, SmallVec};

use super::basis::{Basis, NoRotation};
use super::fold::LinearFold;
use super::kind::BasisKind;
use super::scalar::Scalar;
use super::strings::BasisString;
use crate::engine::batch::BatchKernel;

/// Runtime vtable schema version and callback count.
pub const RUNTIME_ABI_VERSION: (u32, u32) = (2, 22);

/// Arena-local scalar handle. It is invalid after the arena is reset.
pub type ScalarId = u64;
/// Arena-local expansion handle. It is invalid after the arena is reset.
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

/// Arena callback that creates a scalar from real and imaginary components.
pub type ScalarConstantFn = unsafe extern "C" fn(*mut c_void, f64, f64) -> ScalarId;
/// Arena callback that creates a scalar parameter reference.
pub type ScalarParameterFn = unsafe extern "C" fn(*mut c_void, u64) -> ScalarId;
/// Arena callback that combines two scalar handles.
pub type ScalarBinaryFn = unsafe extern "C" fn(*mut c_void, ScalarId, ScalarId) -> ScalarId;
/// Arena callback that transforms one scalar handle.
pub type ScalarUnaryFn = unsafe extern "C" fn(*mut c_void, ScalarId) -> ScalarId;
/// Arena callback that raises a scalar to an integer power.
pub type ScalarPowFn = unsafe extern "C" fn(*mut c_void, ScalarId, i64) -> ScalarId;
/// Arena callback that reads a numeric scalar component.
pub type ScalarComponentFn = unsafe extern "C" fn(*mut c_void, ScalarId, u32) -> f64;
/// Arena callback that creates a real or imaginary scalar projection.
pub type ScalarPartFn = unsafe extern "C" fn(*mut c_void, ScalarId) -> ScalarId;
/// Arena callback that records a kernel failure code.
pub type RuntimeFailFn = unsafe extern "C" fn(*mut c_void, u32);

/// Generated basis-product callback used during expansion products.
///
/// The result depends only on its keys and compiled system size. The runtime
/// can reuse that value within a batch.
pub type ProductCallback =
    unsafe extern "C" fn(*const u64, *const u64, *const RuntimeApi, *mut c_void) -> ExpansionId;
/// Generated basis-adjoint callback used during expansion adjoints.
///
/// The result depends only on its key and compiled system size. The runtime
/// can reuse that value within a batch.
pub type AdjointCallback =
    unsafe extern "C" fn(*const u64, *const RuntimeApi, *mut c_void) -> ExpansionId;

/// Arena callback that creates a zero expansion.
pub type ExpansionEmptyFn = unsafe extern "C" fn(*mut c_void) -> ExpansionId;
/// Arena callback that copies one key and scalar into an expansion.
pub type ExpansionSingleFn = unsafe extern "C" fn(*mut c_void, *const u64, ScalarId) -> ExpansionId;
/// Arena callback that adds expansions and merges equal keys.
pub type ExpansionAddFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, ExpansionId) -> ExpansionId;
/// Arena callback that multiplies expansion coefficients by a scalar.
pub type ExpansionScaleFn = unsafe extern "C" fn(*mut c_void, ExpansionId, ScalarId) -> ExpansionId;
/// Arena callback that multiplies expansions through a basis callback.
pub type ExpansionProductFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, ExpansionId, ProductCallback) -> ExpansionId;
/// Arena callback that takes an adjoint through a basis callback.
pub type ExpansionAdjointFn =
    unsafe extern "C" fn(*mut c_void, ExpansionId, AdjointCallback) -> ExpansionId;
/// Arena callback that emits an expansion for a source row.
pub type EmitExpansionFn = unsafe extern "C" fn(*mut c_void, usize, ExpansionId) -> i32;
/// Copy numeric terms from contiguous key words and real/imaginary factor pairs.
///
/// For a nonempty buffer, both pointers must be aligned and readable for the
/// declared term count and arena word count. The context must be exclusively
/// borrowed for the call. The callback retains no borrowed buffer storage.
/// An empty buffer ignores both pointers.
pub type ExpansionFromBufferFn =
    unsafe extern "C" fn(*mut c_void, *const u64, *const f64, usize) -> ExpansionId;

/// Stable vtable used by LLVM-generated functions to access the per-call arena.
/// Keep the field order in sync with the compiler's LLVM ABI declarations.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RuntimeApi {
    /// Create a constant scalar handle.
    pub scalar_constant: ScalarConstantFn,
    /// Create a parameter scalar handle.
    pub scalar_parameter: ScalarParameterFn,
    /// Add two scalar handles.
    pub scalar_add: ScalarBinaryFn,
    /// Multiply two scalar handles.
    pub scalar_mul: ScalarBinaryFn,
    /// Divide two scalar handles.
    pub scalar_div: ScalarBinaryFn,
    /// Conjugate a scalar handle.
    pub scalar_conj: ScalarUnaryFn,
    /// Take the sine of a scalar handle.
    pub scalar_sin: ScalarUnaryFn,
    /// Take the cosine of a scalar handle.
    pub scalar_cos: ScalarUnaryFn,
    /// Take the real square root of a scalar handle.
    pub scalar_sqrt: ScalarUnaryFn,
    /// Raise a scalar handle to an integer power.
    pub scalar_powi: ScalarPowFn,
    /// Read a component of a numeric scalar.
    pub scalar_component: ScalarComponentFn,
    /// Create an empty expansion handle.
    pub expansion_empty: ExpansionEmptyFn,
    /// Copy a key and coefficient into a one-term expansion.
    pub expansion_single: ExpansionSingleFn,
    /// Merge two expansions by key.
    pub expansion_add: ExpansionAddFn,
    /// Multiply all expansion coefficients by a scalar handle.
    pub expansion_scale: ExpansionScaleFn,
    /// Multiply expansions through the supplied basis product.
    pub expansion_product: ExpansionProductFn,
    /// Conjugate coefficients and apply the supplied basis adjoint.
    pub expansion_adjoint: ExpansionAdjointFn,
    /// Emit an expansion for a selected source row.
    pub emit_expansion: EmitExpansionFn,
    /// Create the real projection of a scalar handle.
    pub scalar_real_part: ScalarPartFn,
    /// Create the imaginary projection of a scalar handle.
    pub scalar_imag_part: ScalarPartFn,
    /// Record a failure code for the current kernel call.
    pub fail: RuntimeFailFn,
    /// Copy numeric terms and compact equal keys in encounter order.
    pub expansion_from_buffer: ExpansionFromBufferFn,
}

/// Scalar factor that a compiled program produces.
#[derive(Clone)]
pub enum RuntimeScalar {
    /// Numeric value for a gate with a known angle.
    Numeric(Complex64),
    /// Symbolic value for a gate whose angle is a surrogate parameter.
    Symbolic(Scalar),
}

impl RuntimeScalar {
    /// Copy or promote the runtime value into a symbolic scalar.
    pub fn to_scalar(&self) -> Scalar {
        match self {
            Self::Numeric(value) => Scalar::constant(*value),
            Self::Symbolic(value) => value.clone(),
        }
    }

    /// Return the numeric value, if this scalar has one.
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

/// One term of an expansion that a compiled program emits.
#[derive(Clone)]
pub struct RuntimeTerm {
    /// Term key, with the word count of the basis.
    pub key: Vec<u64>,
    /// Factor of the term.
    pub factor: RuntimeScalar,
}

/// Linear combination of runtime terms.
pub type RuntimeExpansion = Vec<RuntimeTerm>;

type ArenaKey = SmallVec<[u64; 2]>;

pub(crate) struct ArenaTerm {
    pub(crate) key: ArenaKey,
    pub(crate) factor: RuntimeScalar,
}

impl Clone for ArenaTerm {
    fn clone(&self) -> Self {
        Self {
            key: ArenaKey::from_slice(&self.key),
            factor: self.factor.clone(),
        }
    }
}

type ArenaExpansion = SmallVec<[ArenaTerm; 4]>;

#[cfg(test)]
impl From<RuntimeTerm> for ArenaTerm {
    fn from(term: RuntimeTerm) -> Self {
        Self {
            key: SmallVec::from_vec(term.key),
            factor: term.factor,
        }
    }
}

/// Bounded reuse of pure basis operations on keys derived from the gate.
///
/// Entries own their values rather than arena handles. Resetting a batch removes
/// every entry. Cached addresses are used only during the call that retains
/// their compiled owner.
#[derive(Default)]
struct GateMemo {
    keys: Vec<ArenaKey>,
    products: Vec<(usize, ArenaKey, ArenaKey, ArenaExpansion)>,
    adjoints: Vec<(usize, ArenaKey, ArenaExpansion)>,
}

impl GateMemo {
    const LIMIT: usize = 32;

    fn clear(&mut self) {
        self.keys.clear();
        self.products.clear();
        self.adjoints.clear();
    }

    fn contains(&self, key: &[u64]) -> bool {
        self.keys.iter().any(|value| value.as_slice() == key)
    }

    fn learn(&mut self, expansion: &ArenaExpansion) {
        for term in expansion {
            if self.keys.len() < Self::LIMIT && !self.contains(&term.key) {
                self.keys.push(ArenaKey::from_slice(&term.key));
            }
        }
    }
}

/// Per-batch context passed opaquely to the `RuntimeApi` callbacks.
pub struct RuntimeArena {
    word_count: usize,
    row_count: usize,
    scalars: Vec<RuntimeScalar>,
    expansions: Vec<ArenaExpansion>,
    emitted: Vec<ArenaEmission>,
    failed: bool,
    gate_memo: GateMemo,
}

/// Emitted term together with the input row that produced it.
#[derive(Clone)]
pub struct RuntimeTermWithRow {
    /// Index of the source row in the input batch.
    pub row: usize,
    /// Emitted term.
    pub term: RuntimeTerm,
}

/// Internal emissions retain short keys inline until the engine consumes them.
pub(crate) struct ArenaEmission {
    pub(crate) row: usize,
    pub(crate) term: ArenaTerm,
}

impl ArenaEmission {
    fn into_public(self) -> RuntimeTermWithRow {
        RuntimeTermWithRow {
            row: self.row,
            term: RuntimeTerm {
                key: self.term.key.into_vec(),
                factor: self.term.factor,
            },
        }
    }
}

impl RuntimeArena {
    /// Creates an arena for a batch of `row_count` keys of `word_count` words.
    ///
    /// The gate angle becomes scalar 0, which the program reads as its angle.
    pub fn new(word_count: usize, row_count: usize, angle: RuntimeScalar) -> Self {
        RuntimeArena {
            word_count,
            row_count,
            scalars: vec![angle],
            expansions: Vec::new(),
            emitted: Vec::new(),
            failed: false,
            gate_memo: GateMemo::default(),
        }
    }

    /// Creates an arena without an angle, for queries that use no gate.
    pub fn empty(word_count: usize, row_count: usize) -> Self {
        RuntimeArena {
            word_count,
            row_count,
            scalars: Vec::new(),
            expansions: Vec::new(),
            emitted: Vec::new(),
            failed: false,
            gate_memo: GateMemo::default(),
        }
    }

    /// Reset per-call handles and emissions, then install a new angle.
    pub fn reset(&mut self, word_count: usize, row_count: usize, angle: RuntimeScalar) {
        self.word_count = word_count;
        self.row_count = row_count;
        self.scalars.clear();
        self.scalars.push(angle);
        self.expansions.clear();
        self.emitted.clear();
        self.failed = false;
        self.gate_memo.clear();
    }

    /// Handle of the current angle, valid until the next reset.
    pub fn angle_id(&self) -> ScalarId {
        0
    }

    /// Take ownership of emitted rows and replace the emission buffer with empty storage.
    pub fn take_emitted(&mut self) -> Vec<RuntimeTermWithRow> {
        std::mem::take(&mut self.emitted)
            .into_iter()
            .map(ArenaEmission::into_public)
            .collect()
    }

    /// Move emitted rows into a caller-owned buffer, replacing its contents.
    pub fn drain_emitted_into(&mut self, output: &mut Vec<RuntimeTermWithRow>) {
        output.clear();
        output.extend(self.emitted.drain(..).map(ArenaEmission::into_public));
    }

    /// Exchange emission buffers after releasing the previous output.
    pub(crate) fn drain_inline_emitted_into(&mut self, output: &mut Vec<ArenaEmission>) {
        output.clear();
        std::mem::swap(output, &mut self.emitted);
    }

    /// Emitted branches of the last call, without a copy.
    ///
    /// Each item is the source row, the key words and the factor.
    pub fn emitted(&self) -> impl ExactSizeIterator<Item = (usize, &[u64], &RuntimeScalar)> {
        self.emitted
            .iter()
            .map(|branch| (branch.row, branch.term.key.as_slice(), &branch.term.factor))
    }

    /// Returns true if a callback rejected an argument during the last call.
    pub fn failed(&self) -> bool {
        self.failed
    }

    fn scalar(&self, id: ScalarId) -> Option<&RuntimeScalar> {
        self.scalars.get(usize::try_from(id).ok()?)
    }

    fn expansion(&self, id: ExpansionId) -> Option<&ArenaExpansion> {
        self.expansions.get(usize::try_from(id).ok()?)
    }

    fn reset_row(&mut self) {
        self.scalars.truncate(1);
        self.expansions.clear();
    }
}

/// Reborrows the arena behind the context pointer of a running program.
///
/// Returns `None` for a null pointer.
///
/// # Safety
///
/// `context` must be null or must point to a live, aligned [`RuntimeArena`].
/// No other reference to that arena may be live while the returned reference
/// is in use. The caller picks the lifetime `'a`. It must end before the
/// program or a callback can reach the arena again.
unsafe fn runtime_context<'a>(context: *mut c_void) -> Option<&'a mut RuntimeArena> {
    // SAFETY: the caller guarantees that `context` is null or points to a live
    // `RuntimeArena` that nothing else borrows. `as_mut` maps null to `None`.
    unsafe { context.cast::<RuntimeArena>().as_mut() }
}

fn push_scalar(context: &mut RuntimeArena, scalar: RuntimeScalar) -> ScalarId {
    let id = context.scalars.len() as u64;
    context.scalars.push(scalar);
    id
}

/// Match numeric expansion semantics before later products multiply branch counts.
///
/// Keep first-key order and sum each key in encounter order. Remove exact zeros
/// without a coefficient cutoff. Symbolic expansions retain their existing form.
fn compact_expansion(mut expansion: ArenaExpansion) -> ArenaExpansion {
    if expansion.len() <= 1 {
        if expansion.first().is_some_and(|term| {
            matches!(&term.factor, RuntimeScalar::Numeric(value) if *value == Complex64::new(0.0, 0.0))
        }) {
            expansion.clear();
        }
        return expansion;
    }
    if expansion
        .iter()
        .any(|term| matches!(term.factor, RuntimeScalar::Symbolic(_)))
    {
        return expansion;
    }
    let zero = Some(Complex64::new(0.0, 0.0));
    // Linear lookup avoids a hash table for the usual small local expansion.
    // Larger expansions use an index to bound the cost of key lookup.
    let mut index = (expansion.len() > 32).then(std::collections::HashMap::new);
    let mut kept = 0;
    for read in 0..expansion.len() {
        if expansion[read].factor.numeric_value() == zero {
            continue;
        }
        let position = match index.as_ref() {
            Some(index) => index.get(&expansion[read].key).copied(),
            None => expansion[..kept]
                .iter()
                .position(|value| value.key == expansion[read].key),
        };
        if let Some(position) = position {
            expansion[position].factor = expansion[position].factor.add(&expansion[read].factor);
        } else {
            if let Some(index) = index.as_mut() {
                index.insert(ArenaKey::from_slice(&expansion[read].key), kept);
            }
            expansion.swap(kept, read);
            kept += 1;
        }
    }
    expansion.truncate(kept);
    expansion.retain(|term| term.factor.numeric_value() != zero);
    expansion
}

fn push_expansion(context: &mut RuntimeArena, expansion: ArenaExpansion) -> ExpansionId {
    let id = context.expansions.len() as u64;
    context.expansions.push(compact_expansion(expansion));
    id
}

unsafe extern "C" fn api_scalar_constant(context: *mut c_void, re: f64, im: f64) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(0);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_scalar(context, RuntimeScalar::Numeric(Complex64::new(re, im)))
}

unsafe extern "C" fn api_scalar_parameter(context: *mut c_void, index: u64) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(1);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(2);
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::add)
}

unsafe extern "C" fn api_scalar_mul(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(3);
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::mul)
}

unsafe extern "C" fn api_scalar_div(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(4);
    api_scalar_binary(context, lhs, rhs, RuntimeScalar::div)
}

fn api_scalar_binary(
    context: *mut c_void,
    lhs: ScalarId,
    rhs: ScalarId,
    op: fn(&RuntimeScalar, &RuntimeScalar) -> RuntimeScalar,
) -> ScalarId {
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(5);
    api_scalar_unary(context, value, 0)
}
unsafe extern "C" fn api_scalar_sin(context: *mut c_void, value: ScalarId) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(6);
    api_scalar_unary(context, value, 1)
}
unsafe extern "C" fn api_scalar_cos(context: *mut c_void, value: ScalarId) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(7);
    api_scalar_unary(context, value, 2)
}
unsafe extern "C" fn api_scalar_sqrt(context: *mut c_void, value: ScalarId) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(8);
    api_scalar_unary(context, value, 3)
}

fn api_scalar_unary(context: *mut c_void, value: ScalarId, op: u32) -> ScalarId {
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(9);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(10);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return f64::NAN;
    };
    context
        .scalar(value)
        .map_or(f64::NAN, |value| value.component(component))
}

unsafe extern "C" fn api_scalar_real_part(context: *mut c_void, value: ScalarId) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(18);
    api_scalar_part(context, value, true)
}
unsafe extern "C" fn api_scalar_imag_part(context: *mut c_void, value: ScalarId) -> ScalarId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(19);
    api_scalar_part(context, value, false)
}

fn api_scalar_part(context: *mut c_void, value: ScalarId, real: bool) -> ScalarId {
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(11);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    push_expansion(context, SmallVec::new())
}

unsafe extern "C" fn api_expansion_single(
    context: *mut c_void,
    key: *const u64,
    scalar: ScalarId,
) -> ExpansionId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(12);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    if key.is_null() {
        context.failed = true;
        return INVALID_HANDLE;
    }
    let Some(factor) = context.scalar(scalar).cloned() else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    // SAFETY: `key` is non-null (checked above). The program contract for
    // `expansion_single` is that `key` points to one readable key of
    // `context.word_count` words. The slice is copied before the call returns.
    let key = SmallVec::from_slice(unsafe { std::slice::from_raw_parts(key, context.word_count) });
    push_expansion(context, smallvec![ArenaTerm { key, factor }])
}

unsafe extern "C" fn api_expansion_add(
    context: *mut c_void,
    lhs: ExpansionId,
    rhs: ExpansionId,
) -> ExpansionId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(13);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let (Some(lhs), Some(rhs)) = (context.expansion(lhs), context.expansion(rhs)) else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    let mut result = ArenaExpansion::with_capacity(lhs.len() + rhs.len());
    result.extend(lhs.iter().chain(rhs).cloned());
    push_expansion(context, result)
}

unsafe extern "C" fn api_expansion_scale(
    context: *mut c_void,
    expansion: ExpansionId,
    scalar: ScalarId,
) -> ExpansionId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(14);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    let (Some(expansion), Some(scalar)) = (context.expansion(expansion), context.scalar(scalar))
    else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    let result = expansion
        .iter()
        .map(|term| ArenaTerm {
            key: ArenaKey::from_slice(&term.key),
            factor: scalar.mul(&term.factor),
        })
        .collect();
    push_expansion(context, result)
}

fn append_scaled(result: &mut ArenaExpansion, source: &ArenaExpansion, factor: &RuntimeScalar) {
    result.extend(source.iter().map(|term| ArenaTerm {
        key: ArenaKey::from_slice(&term.key),
        factor: factor.mul(&term.factor),
    }));
}

unsafe extern "C" fn api_expansion_product(
    context: *mut c_void,
    lhs: ExpansionId,
    rhs: ExpansionId,
    callback: ProductCallback,
) -> ExpansionId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(15);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some((lhs, rhs)) = unsafe { runtime_context(context) }
        .and_then(|c| Some((c.expansion(lhs)?.clone(), c.expansion(rhs)?.clone())))
    else {
        // SAFETY: `context` is the arena pointer that this module gave to the
        // running program (see `invoke_action_into` and the query methods). The call
        // holds no other reference to the arena, and the reference ends before any
        // callback runs.
        if let Some(context) = unsafe { runtime_context(context) } {
            context.failed = true;
        }
        return INVALID_HANDLE;
    };
    let mut result = SmallVec::new();
    for left in &lhs {
        for right in &rhs {
            // SAFETY: This is the arena supplied by the running program. The
            // borrow ends before the callback can re-enter the arena.
            let Some(arena) = (unsafe { runtime_context(context) }) else {
                return INVALID_HANDLE;
            };
            let memoize =
                arena.gate_memo.contains(&left.key) && arena.gate_memo.contains(&right.key);
            let factor = left.factor.mul(&right.factor);
            let cached = memoize
                .then(|| {
                    arena.gate_memo.products.iter().find(|entry| {
                        entry.0 == callback as usize && entry.1 == left.key && entry.2 == right.key
                    })
                })
                .flatten();
            if let Some(cached) = cached {
                append_scaled(&mut result, &cached.3, &factor);
                continue;
            }
            #[cfg(feature = "runtime-profiling")]
            crate::profiling::count(22);
            // SAFETY: The callback belongs to the live compiled program.
            // Both owned keys outlive the call. No arena borrow is used
            // across the call, so the callback may re-enter the runtime.
            let expansion = unsafe {
                callback(
                    left.key.as_ptr(),
                    right.key.as_ptr(),
                    runtime_api(),
                    context,
                )
            };
            // SAFETY: The callback has returned and holds no arena borrow.
            let Some(arena) = (unsafe { runtime_context(context) }) else {
                return INVALID_HANDLE;
            };
            let Some(product) = arena.expansion(expansion) else {
                arena.failed = true;
                return INVALID_HANDLE;
            };
            append_scaled(&mut result, product, &factor);
            if memoize
                && !arena.failed
                && product.len() <= GateMemo::LIMIT
                && arena.gate_memo.products.len() < GateMemo::LIMIT
            {
                let cached = product.clone();
                arena.gate_memo.learn(&cached);
                arena.gate_memo.products.push((
                    callback as usize,
                    ArenaKey::from_slice(&left.key),
                    ArenaKey::from_slice(&right.key),
                    cached,
                ));
            }
        }
    }
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(16);
    let Some(expansion) =
        // SAFETY: `context` is the arena pointer that this module gave to the
        // running program (see `invoke_action_into` and the query methods). The call
        // holds no other reference to the arena, and the reference ends before any
        // callback runs.
        unsafe { runtime_context(context) }.and_then(|c| Some(c.expansion(expansion)?.clone()))
    else {
        // SAFETY: `context` is the arena pointer that this module gave to the
        // running program (see `invoke_action_into` and the query methods). The call
        // holds no other reference to the arena, and the reference ends before any
        // callback runs.
        if let Some(context) = unsafe { runtime_context(context) } {
            context.failed = true;
        }
        return INVALID_HANDLE;
    };
    let mut result = SmallVec::new();
    for term in &expansion {
        // SAFETY: This is the arena supplied by the running program. The
        // borrow ends before the callback can re-enter the arena.
        let Some(arena) = (unsafe { runtime_context(context) }) else {
            return INVALID_HANDLE;
        };
        let memoize = arena.gate_memo.contains(&term.key);
        let factor = term.factor.unary(0);
        let cached = memoize
            .then(|| {
                arena
                    .gate_memo
                    .adjoints
                    .iter()
                    .find(|entry| entry.0 == callback as usize && entry.1 == term.key)
            })
            .flatten();
        if let Some(cached) = cached {
            append_scaled(&mut result, &cached.2, &factor);
            continue;
        }
        #[cfg(feature = "runtime-profiling")]
        crate::profiling::count(23);
        // SAFETY: The callback belongs to the live compiled program. The
        // owned key outlives the call and no arena borrow crosses the call.
        let adjoint = unsafe { callback(term.key.as_ptr(), runtime_api(), context) };
        // SAFETY: The callback has returned and holds no arena borrow.
        let Some(arena) = (unsafe { runtime_context(context) }) else {
            return INVALID_HANDLE;
        };
        let Some(values) = arena.expansion(adjoint) else {
            arena.failed = true;
            return INVALID_HANDLE;
        };
        append_scaled(&mut result, values, &factor);
        if memoize
            && !arena.failed
            && values.len() <= GateMemo::LIMIT
            && arena.gate_memo.adjoints.len() < GateMemo::LIMIT
        {
            let cached = values.clone();
            arena.gate_memo.learn(&cached);
            arena.gate_memo.adjoints.push((
                callback as usize,
                ArenaKey::from_slice(&term.key),
                cached,
            ));
        }
    }
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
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
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(17);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return -1;
    };
    if row >= context.row_count {
        context.failed = true;
        return -1;
    }
    let Some(expansion) = usize::try_from(expansion)
        .ok()
        .and_then(|index| context.expansions.get_mut(index))
        .map(std::mem::take)
    else {
        context.failed = true;
        return -1;
    };
    // Emission invalidates the row handles. Transfer the terms before reset.
    context.emitted.extend(
        expansion
            .into_iter()
            .map(|term| ArenaEmission { row, term }),
    );
    context.reset_row();
    0
}

unsafe extern "C" fn api_fail(context: *mut c_void, _code: u32) {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(20);
    // SAFETY: `context` is the arena pointer that this module gave to the
    // running program (see `invoke_action_into` and the query methods). The call
    // holds no other reference to the arena, and the reference ends before any
    // callback runs.
    if let Some(context) = unsafe { runtime_context(context) } {
        context.failed = true;
    }
}

unsafe extern "C" fn api_expansion_from_buffer(
    context: *mut c_void,
    keys: *const u64,
    factors: *const f64,
    count: usize,
) -> ExpansionId {
    #[cfg(feature = "runtime-profiling")]
    crate::profiling::count(21);
    // SAFETY: The running program supplies its exclusively borrowed arena.
    // This callback does not invoke generated code or retain an arena borrow.
    let Some(context) = (unsafe { runtime_context(context) }) else {
        return INVALID_HANDLE;
    };
    if count == 0 {
        return push_expansion(context, SmallVec::new());
    }
    let lengths = context
        .word_count
        .checked_mul(count)
        .zip(count.checked_mul(2));
    let Some((key_count, factor_count)) = lengths.filter(|&(keys_len, factors_len)| {
        context.word_count != 0
            && keys_len <= isize::MAX as usize / std::mem::size_of::<u64>()
            && factors_len <= isize::MAX as usize / std::mem::size_of::<f64>()
    }) else {
        context.failed = true;
        return INVALID_HANDLE;
    };
    if keys.is_null() || factors.is_null() {
        context.failed = true;
        return INVALID_HANDLE;
    }
    // SAFETY: The program supplies aligned readable buffers of the checked
    // lengths. Both slices are copied before this synchronous call returns.
    let (keys, factors) = unsafe {
        (
            std::slice::from_raw_parts(keys, key_count),
            std::slice::from_raw_parts(factors, factor_count),
        )
    };
    let (factors, _) = factors.as_chunks::<2>();
    let terms = keys
        .chunks_exact(context.word_count)
        .zip(factors)
        .filter(|(_, factor)| factor[0] != 0.0 || factor[1] != 0.0)
        .map(|(key, factor)| ArenaTerm {
            key: ArenaKey::from_slice(key),
            factor: RuntimeScalar::Numeric(Complex64::new(factor[0], factor[1])),
        })
        .collect();
    push_expansion(context, terms)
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
    expansion_from_buffer: api_expansion_from_buffer,
};

/// Borrow the process-wide arena callback table used by generated code.
pub fn runtime_api() -> &'static RuntimeApi {
    &RUNTIME_API
}

/// Action kind for generator conjugation by a rotation.
pub const ACTION_ROTATION: u32 = 0;
/// Action kind for basis-defined noise.
pub const ACTION_NOISE: u32 = 1;
/// Action kind for the product of a key and generator.
pub const ACTION_PRODUCT: u32 = 2;
/// Action kind reserved for basis adjoints in the runtime ABI.
pub const ACTION_ADJOINT: u32 = 3;
/// Sentinel returned when an arena handle cannot be produced.
pub const INVALID_HANDLE: u64 = u64::MAX;

// Action kind 3 is reserved for the adjoint. The engine never passes it.

/// Flag bit 0. Every compiled basis sets it.
pub const FLAG_HAS_ACTION: u64 = 1 << 0;
/// Descriptor flag for explicit generator-phase handling.
pub const FLAG_HAS_GENERATOR_PHASE: u64 = 1 << 1;
/// Descriptor flag for a symbolic action entry point.
pub const FLAG_HAS_SYMBOLIC_ACTION: u64 = 1 << 2;
// Bits 2, 7 and 8 mean a symbolic action, a product and an adjoint. The
// compiler sets them and the engine does not read them.
/// Descriptor flag for a basis-defined noise action.
pub const FLAG_HAS_NOISE_ACTION: u64 = 1 << 3;
/// Descriptor flag for the basis keep predicate.
pub const FLAG_HAS_KEEP: u64 = 1 << 4;
/// Descriptor flag for the basis noise-key query.
pub const FLAG_HAS_NOISE_KEY: u64 = 1 << 5;
/// Descriptor flag for Clifford frame deferral.
pub const FLAG_SUPPORTS_FRAME: u64 = 1 << 6;
/// Descriptor flag for a basis-product action.
pub const FLAG_HAS_PRODUCT: u64 = 1 << 7;
/// Descriptor flag for a basis-adjoint action.
pub const FLAG_HAS_ADJOINT: u64 = 1 << 8;
/// Descriptor flag for a compiler-proven two-branch XOR rotation.
pub const FLAG_BINARY_ROTATION: u64 = 1 << 9;

/// Compiled dynamic action ABI using an arena and emitted expansions.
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

/// Compiled query ABI writing one u32 weight for each input row.
pub type WeightQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut u32) -> i32;
/// Compiled query ABI writing one i64 value for each input row.
pub type IntegerQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut i64) -> i32;
/// Compiled query ABI writing complex overlaps as real/imaginary pairs.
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
/// Compiled query ABI writing canonical key words for each input row.
pub type CanonicalQueryFn =
    unsafe extern "C" fn(*const u64, usize, usize, *const RuntimeApi, *mut c_void, *mut u64) -> i32;
/// Compiled generator query that writes a linear selection mask.
pub type FoldFn = unsafe extern "C" fn(*const u64, *const RuntimeApi, *mut c_void, *mut u64) -> i32;

/// Return zero for an unchanged row. Otherwise return its sine sign.
pub(crate) type RotationSignFn = unsafe extern "C" fn(*const u64, *const u64) -> i32;

/// Public construction data for one compiled basis and one unit count.
///
/// Each address field holds the entry point of one compiled function, or
/// `None` if the basis does not define that function.
pub struct CompiledBasisSpec {
    /// Name of the basis class.
    pub basis_name: String,
    /// Identity string that term files of this basis carry.
    pub file_identity: String,
    /// SHA-256 digest of the basis program.
    pub source_hash: [u8; 32],
    /// Built-in layout that the basis matches, or the custom layout.
    pub kind: BasisKind,
    /// Number of units in the system.
    pub n_units: usize,
    /// Number of key bits for each unit.
    pub bits_per_unit: usize,
    /// Number of state bits for each unit. It is not zero and is at most
    /// `bits_per_unit`.
    pub state_bits_per_unit: usize,
    /// Number of 64-bit words in one key.
    pub word_count: usize,
    /// Upper bound on key positions for each unit of weight, if the compiler
    /// proved one. The engine uses it to size inline storage rows.
    pub max_positions_per_weight: Option<usize>,
    /// Capability bits such as `FLAG_HAS_ACTION`.
    pub flags: u64,
    /// Action that emits expansions through the runtime callbacks.
    pub dynamic_action: Option<usize>,
    /// Action for a symbolic angle.
    pub symbolic_action: Option<usize>,
    /// Numeric action that writes a fixed number of branches for each row.
    pub fixed_action: Option<usize>,
    /// Upper bound on branches for each row of the fixed action. It must not
    /// be zero when `fixed_action` is present.
    pub max_fixed_branches: usize,
    /// Weight query.
    pub weight: Option<usize>,
    /// Overlap query with a computational state.
    pub overlap: Option<usize>,
    /// Query for the canonical form of a key.
    pub canonical: Option<usize>,
    /// Keep predicate for truncation.
    pub keep: Option<usize>,
    /// Query for the noise key of a term.
    pub noise_key: Option<usize>,
    /// Fold that gives the linear predicate of unchanged rows.
    pub fold: Option<usize>,
    /// Query for the sine sign of a binary rotation.
    pub rotation_sign: Option<usize>,
}

/// Largest total key width in bits that a compiled basis may declare.
const MAX_KEY_BITS: usize = 4096;

/// A [`CompiledBasisSpec`] failed a consistency check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompiledBasisError {
    /// The unit counts, bit widths, or word count do not describe a valid key layout.
    InvalidDimensions,
    /// The named kernel address is zero.
    NullAddress(&'static str),
    /// No action kernel is present.
    NoAction,
    /// A fixed action is present and its branch limit is zero.
    ZeroBranchLimit,
}

impl std::fmt::Display for CompiledBasisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions => f.write_str("invalid compiled basis dimensions"),
            Self::NullAddress(name) => {
                write!(f, "compiled function address {name:?} must be nonzero")
            }
            Self::NoAction => f.write_str("compiled basis has no action kernel"),
            Self::ZeroBranchLimit => {
                f.write_str("compiled fixed action needs a branch limit above zero")
            }
        }
    }
}

impl std::error::Error for CompiledBasisError {}

impl CompiledBasisSpec {
    /// Checks the metadata and the addresses without using any address.
    fn validate(&self) -> Result<(), CompiledBasisError> {
        let expected_words = self
            .n_units
            .checked_mul(self.bits_per_unit)
            .filter(|bits| *bits <= MAX_KEY_BITS)
            .map(|bits| bits.div_ceil(64).max(1).next_power_of_two());
        if self.n_units == 0
            || self.bits_per_unit == 0
            || self.state_bits_per_unit == 0
            || self.state_bits_per_unit > self.bits_per_unit
            || self.word_count == 0
            || expected_words != Some(self.word_count)
        {
            return Err(CompiledBasisError::InvalidDimensions);
        }
        let addresses = [
            ("action", self.dynamic_action),
            ("symbolic_action", self.symbolic_action),
            ("fixed_action", self.fixed_action),
            ("weight", self.weight),
            ("overlap", self.overlap),
            ("canonical", self.canonical),
            ("keep", self.keep),
            ("noise_key", self.noise_key),
            ("fold", self.fold),
            ("rotation_sign", self.rotation_sign),
        ];
        if let Some((name, _)) = addresses.iter().find(|(_, address)| *address == Some(0)) {
            return Err(CompiledBasisError::NullAddress(name));
        }
        if self.dynamic_action.is_none()
            && self.symbolic_action.is_none()
            && self.fixed_action.is_none()
        {
            return Err(CompiledBasisError::NoAction);
        }
        if self.fixed_action.is_some() && self.max_fixed_branches == 0 {
            return Err(CompiledBasisError::ZeroBranchLimit);
        }
        Ok(())
    }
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
    pub(crate) rotation_sign: Option<RotationSignFn>,
}

/// Optional query of a compiled basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    /// Weight of a key.
    Weight,
    /// Overlap of a key with a computational state.
    Overlap,
    /// Canonical form of a key.
    Canonical,
    /// Keep predicate.
    Keep,
    /// Integer noise key.
    NoiseKey,
    /// Sine sign of a binary rotation.
    RotationSign,
}

/// Inputs of one compiled action call over a batch of keys.
pub struct ActionCall<'a> {
    /// Key words of all rows, `rows * word_count` words in row order.
    pub keys: &'a [u64],
    /// Number of keys in `keys`.
    pub rows: usize,
    /// Words of the generator key, `word_count` words.
    pub generator: &'a [u64],
    /// Rotation angle or other action parameter.
    pub angle: RuntimeScalar,
    /// Constant phase factor that the action applies.
    pub phase: Complex64,
    /// One of the `ACTION_*` constants.
    pub kind: u32,
    /// True to run the symbolic action, false to run the numeric action.
    pub symbolic: bool,
}

impl CompiledBasis {
    /// Builds a per-run descriptor from compiler-owned machine-code addresses.
    ///
    /// The function rejects metadata that is inconsistent in itself. It
    /// checks the unit counts and bit widths, the word count against the key
    /// layout, the branch limit of the fixed action, that at least one action
    /// address is present, and that no address is null. It cannot check that
    /// an address is a function with the declared ABI.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledBasisError`] when a check above fails. No address is
    /// used in that case.
    ///
    /// # Safety
    ///
    /// Every `Some` address must point to a live function with its declared
    /// ABI. The caller must retain every executable owner for the
    /// descriptor's full lifetime. The callback implementations must obey the
    /// input and output layouts used by this module.
    ///
    /// The metadata must describe the compiled basis exactly. Optional
    /// limits and flags must match the callback behavior. The engine uses
    /// this metadata in safe calls, so incorrect values can cause invalid
    /// memory access. This is the trust assumption that remains after the
    /// checks, because Rust cannot inspect machine code.
    pub unsafe fn try_new(spec: CompiledBasisSpec) -> Result<Self, CompiledBasisError> {
        spec.validate()?;
        // SAFETY: `transmute` from `usize` to a function pointer compiles only
        // when both have the same size. `validate` rejected null addresses.
        // The caller guarantees that each `Some` address points to a live
        // function with the ABI of its field type (see `# Safety`). No address
        // is called here.
        Ok(unsafe {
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
                rotation_sign: spec.rotation_sign.map(|p| std::mem::transmute(p)),
            }
        })
    }

    /// Returns the number of units in the system.
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Returns the number of key bits for each unit.
    pub fn bits_per_unit(&self) -> usize {
        self.bits_per_unit
    }

    /// Returns the number of 64-bit words in one key.
    pub fn word_count(&self) -> usize {
        self.word_count
    }

    /// Returns the proven bound on key positions for each unit of weight, if any.
    pub fn max_positions_per_weight(&self) -> Option<usize> {
        self.max_positions_per_weight
    }

    /// Returns the number of state bits for each unit.
    pub fn state_bits_per_unit(&self) -> usize {
        self.state_bits_per_unit
    }

    /// Returns the name of the basis class.
    pub fn basis_name(&self) -> &str {
        &self.basis_name
    }

    /// Returns the identity string that term files of this basis carry.
    pub fn file_identity(&self) -> &str {
        &self.file_identity
    }

    /// Returns the SHA-256 digest of the basis program.
    pub fn source_hash(&self) -> &[u8; 32] {
        &self.source_hash
    }

    /// Returns the built-in layout that the basis matches.
    pub fn kind(&self) -> BasisKind {
        self.kind
    }

    /// Returns the capability bits.
    pub fn flags(&self) -> u64 {
        self.flags
    }

    /// Whether every bit in `flag` is set in the descriptor.
    pub fn has_flag(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    /// Runs the compiled action on a batch of keys and returns every emitted branch.
    ///
    /// The arena lives only for this call. Use [`Self::invoke_action_into`] to
    /// reuse one arena across calls.
    ///
    /// # Errors
    ///
    /// Returns an error if the basis has no matching action, if the key or
    /// generator width does not match the basis, or if the compiled program
    /// reports a failure.
    pub fn invoke_action(
        &self,
        call: ActionCall<'_>,
    ) -> Result<Vec<RuntimeTermWithRow>, &'static str> {
        let mut arena = RuntimeArena::empty(self.word_count, call.rows);
        self.invoke_action_into(&mut arena, call)?;
        Ok(arena.take_emitted())
    }

    /// Runs the compiled action and leaves the emitted branches in `arena`.
    ///
    /// The call resets `arena` first. Read the result with
    /// [`RuntimeArena::take_emitted`] or [`RuntimeArena::drain_emitted_into`].
    ///
    /// # Errors
    ///
    /// Returns an error if the basis has no matching action, if the key or
    /// generator width does not match the basis, or if the compiled program
    /// or one of its helpers reports a failure.
    pub fn invoke_action_into(
        &self,
        arena: &mut RuntimeArena,
        call: ActionCall<'_>,
    ) -> Result<(), &'static str> {
        let ActionCall {
            keys,
            rows,
            generator,
            angle,
            phase,
            kind,
            symbolic,
        } = call;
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
        if !symbolic && kind == ACTION_ROTATION {
            arena.gate_memo.keys.push(SmallVec::from_slice(generator));
            if generator.iter().any(|word| *word != 0) {
                arena.gate_memo.keys.push(smallvec![0; self.word_count]);
            }
        }
        // SAFETY: `function` is a live function with the descriptor ABI, by the
        // contract of `CompiledBasis::try_new`. The checks above give
        // `keys.len() == rows * word_count` and `generator.len() == word_count`.
        // The arena was reset to that width. Its pointer comes from the
        // exclusive `arena` borrow, and `arena` is not used until the call ends.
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

    /// Returns the linear fold of the rows that the rotation generated by
    /// `generator` leaves unchanged.
    ///
    /// The result is `None` if the basis has no fold or if the fold does not
    /// apply to this generator.
    ///
    /// # Errors
    ///
    /// Returns an error if `W` is not the word count of the basis or if the
    /// compiled fold or one of its helpers reports a failure.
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
        // SAFETY: `function` is a live function with the fold ABI, by the
        // contract of `CompiledBasis::try_new`. `word_count == W` was checked above,
        // so the generator and `mask` both hold the `W` words the fold reads and
        // writes. The context pointer comes from the exclusive local `arena`,
        // which is not used until the call ends.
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

    /// Returns true if this basis defines `query`.
    pub fn has_query(&self, query: Query) -> bool {
        match query {
            Query::Weight => self.weight.is_some(),
            Query::Overlap => self.overlap.is_some(),
            Query::Canonical => self.canonical.is_some(),
            Query::Keep => self.keep.is_some(),
            Query::NoiseKey => self.noise_key.is_some(),
            Query::RotationSign => self.rotation_sign.is_some(),
        }
    }

    /// Returns the fixed action as a kernel for batches of `batch_size` rows.
    pub fn fixed_kernel(&self, batch_size: usize) -> Option<BatchKernel> {
        self.fixed_action.map(|action| {
            BatchKernel::from_compiled(
                action,
                self.word_count,
                self.n_units,
                self.max_fixed_branches,
                batch_size,
            )
        })
    }

    /// Writes the mask whose odd overlap selects the keys that a gate changes.
    ///
    /// Returns false if the basis or the generator has no such mask.
    ///
    /// # Errors
    ///
    /// Returns an error for a width mismatch or a failure of the kernel.
    pub fn commutation_mask(
        &self,
        generator: &[u64],
        mask: &mut [u64],
    ) -> Result<bool, &'static str> {
        let Some(function) = self.fold else {
            return Ok(false);
        };
        if generator.len() != self.word_count || mask.len() != self.word_count {
            return Err("compiled fold width mismatch");
        }
        let mut arena = RuntimeArena::empty(self.word_count, 0);
        // SAFETY: `function` is a live function with the fold ABI, by the
        // contract of `CompiledBasis::try_new`. The check above gives both
        // slices the `word_count` words that the fold reads and writes. The
        // context pointer comes from the exclusive local `arena`, which is not
        // used until the call ends.
        let status = unsafe {
            function(
                generator.as_ptr(),
                runtime_api(),
                (&mut arena as *mut RuntimeArena).cast(),
                mask.as_mut_ptr(),
            )
        };
        if arena.failed() {
            return Err("compiled fold helper failed");
        }
        match status {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err("compiled fold returned failure"),
        }
    }

    /// Writes the sine sign of each row, or zero for an unchanged row.
    ///
    /// # Errors
    ///
    /// Returns an error for an absent query, a width mismatch or an invalid
    /// sign.
    pub fn rotation_signs(
        &self,
        generator: &[u64],
        keys: &[u64],
        signs: &mut [i8],
    ) -> Result<(), &'static str> {
        let function = self
            .rotation_sign
            .ok_or("compiled basis has no rotation sign query")?;
        self.validate_query_keys(keys, signs.len())?;
        if generator.len() != self.word_count {
            return Err("compiled rotation sign width mismatch");
        }
        for (key, sign) in keys.chunks_exact(self.word_count).zip(signs) {
            // SAFETY: `function` is a live function with the rotation sign ABI,
            // by the contract of `CompiledBasis::try_new`. `key` and
            // `generator` both hold the `word_count` words that it reads.
            *sign = match unsafe { function(key.as_ptr(), generator.as_ptr()) } {
                0 => 0,
                1 => 1,
                -1 => -1,
                _ => return Err("compiled rotation sign is invalid"),
            };
        }
        Ok(())
    }

    /// Query one basis weight for each row.
    ///
    /// # Errors
    ///
    /// Returns an error for an absent query, invalid key layout or kernel failure.
    pub fn weight_batch(&self, keys: &[u64], rows: usize) -> Result<Vec<u32>, &'static str> {
        let function = self.weight.ok_or("compiled basis has no weight query")?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0u32; rows];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: `function` is a live function with the weight query ABI, by
        // the contract of `CompiledBasis::try_new`. `validate_query_keys` gave
        // `keys.len() == rows * word_count`. `output` holds `rows` `u32`
        // values. The context pointer comes from the exclusive local `arena`,
        // which is not used until the call ends.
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

    /// Query basis keep values or noise keys for each row.
    ///
    /// # Errors
    ///
    /// Returns an error for an absent query, invalid key layout or kernel failure.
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
        // SAFETY: `function` is a live function with the integer query ABI, by
        // the contract of `CompiledBasis::try_new`. `validate_query_keys` gave
        // `keys.len() == rows * word_count`. `output` holds `rows` `i64`
        // values. The context pointer comes from the exclusive local `arena`,
        // which is not used until the call ends.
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

    /// Query complex overlaps against a computational state.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input dimensions, an absent query or kernel failure.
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
        // SAFETY: `function` is a live function with the overlap query ABI, by
        // the contract of `CompiledBasis::try_new`. `validate_query_keys` gave
        // `keys.len() == rows * word_count`. `state` is passed with its own
        // length. `output` holds `rows * 2` `f64` values. The context pointer
        // comes from the exclusive local `arena`, which is not used until the
        // call ends.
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
        let (values, _) = output.as_chunks::<2>();
        Ok(values
            .iter()
            .map(|[re, im]| Complex64::new(*re, *im))
            .collect())
    }

    /// Return canonical key words in input row order.
    ///
    /// # Errors
    ///
    /// Returns an error for an absent query, invalid key layout or kernel failure.
    pub fn canonical_batch(&self, keys: &[u64], rows: usize) -> Result<Vec<u64>, &'static str> {
        let function = self
            .canonical
            .ok_or("compiled basis has no canonical-key query")?;
        self.validate_query_keys(keys, rows)?;
        let mut output = vec![0u64; rows * self.word_count];
        let mut arena = RuntimeArena::empty(self.word_count, rows);
        // SAFETY: `function` is a live function with the canonical query ABI,
        // by the contract of `CompiledBasis::try_new`. `validate_query_keys` gave
        // `keys.len() == rows * word_count`. `output` holds
        // `rows * word_count` words. The context pointer comes from the
        // exclusive local `arena`, which is not used until the call ends.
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
    use super::{
        compact_expansion, numeric_mul, numeric_powi, BasisKind, CompiledBasis, CompiledBasisError,
        CompiledBasisSpec, RuntimeScalar, RuntimeTerm, FLAG_HAS_ACTION,
    };
    use num_complex::Complex64;
    use smallvec::smallvec;

    fn arena_terms(terms: super::RuntimeExpansion) -> super::ArenaExpansion {
        terms.into_iter().map(super::ArenaTerm::from).collect()
    }

    #[test]
    fn public_and_internal_emissions_preserve_wide_keys_and_row_order() {
        for width in [1, 2, 4, 64] {
            let key: Vec<_> = (0..width).map(|index| u64::MAX - index as u64).collect();
            let emit = |arena: &mut super::RuntimeArena| {
                for row in 0..2 {
                    let pointer = std::ptr::from_mut(arena).cast();
                    // SAFETY: The live arena owns scalar zero. The key has
                    // exactly its declared width and remains live through the
                    // synchronous callback. No arena borrow crosses the call.
                    let id = unsafe { super::api_expansion_single(pointer, key.as_ptr(), 0) };
                    // SAFETY: The new expansion ID is live in the same arena.
                    // Each row is inside its declared row count of two.
                    assert_eq!(unsafe { super::api_emit_expansion(pointer, row, id) }, 0);
                }
            };
            let mut arena = super::RuntimeArena::new(width, 2, RuntimeScalar::Numeric(0.5.into()));
            emit(&mut arena);
            let public = arena.take_emitted();
            emit(&mut arena);
            let mut internal = Vec::new();
            arena.drain_inline_emitted_into(&mut internal);
            for _ in 0..3 {
                arena.reset(width, 2, RuntimeScalar::Numeric(0.5.into()));
                emit(&mut arena);
                arena.drain_inline_emitted_into(&mut internal);
                assert!(arena.emitted.is_empty());
                assert_eq!(internal.len(), 2);
            }
            drop(arena);
            for (row, (left, right)) in public.iter().zip(&internal).enumerate() {
                assert_eq!(left.row, row);
                assert_eq!(right.row, row);
                assert_eq!(left.term.key, key);
                assert_eq!(right.term.key.as_slice(), key.as_slice());
                assert_eq!(left.term.factor.numeric_value(), Some(0.5.into()));
                assert_eq!(right.term.factor.numeric_value(), Some(0.5.into()));
            }
            assert_eq!(public.len(), 2);
            assert_eq!(internal.len(), 2);
        }
    }

    #[test]
    fn numeric_expansions_merge_keys_and_remove_only_exact_zeros() {
        for copies in [1, 20] {
            let mut terms = Vec::new();
            for _ in 0..copies {
                for (key, value) in [(3, 2.0), (1, 0.0), (3, -2.0), (2, 1e-300)] {
                    terms.push(RuntimeTerm {
                        key: vec![key, 7],
                        factor: RuntimeScalar::Numeric(Complex64::new(value, 0.0)),
                    });
                }
            }
            let result = compact_expansion(arena_terms(terms));
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].key.as_slice(), &[2, 7]);
            let value = result[0].factor.numeric_value().unwrap().re;
            assert!((value / (copies as f64 * 1e-300) - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn numeric_expansion_order_is_first_key_then_encounter_order() {
        let terms = [(9, 1e16), (2, 4.0), (9, -1e16), (9, 1.0)]
            .into_iter()
            .map(|(key, value)| RuntimeTerm {
                key: vec![key],
                factor: RuntimeScalar::Numeric(Complex64::new(value, 0.0)),
            })
            .collect();
        let result = compact_expansion(arena_terms(terms));
        assert_eq!(
            result.iter().map(|term| term.key[0]).collect::<Vec<_>>(),
            vec![9, 2]
        );
        assert_eq!(
            result[0].factor.numeric_value(),
            Some(Complex64::new(1.0, 0.0))
        );
    }

    #[test]
    fn symbolic_expansion_keeps_its_representation() {
        let terms = vec![
            RuntimeTerm {
                key: vec![1],
                factor: RuntimeScalar::Symbolic(super::Scalar::parameter(0)),
            },
            RuntimeTerm {
                key: vec![1],
                factor: RuntimeScalar::Numeric(Complex64::new(0.0, 0.0)),
            },
        ];
        let result = compact_expansion(arena_terms(terms));
        assert_eq!(result.len(), 2);
        assert!(matches!(result[0].factor, RuntimeScalar::Symbolic(_)));
    }

    #[test]
    fn numeric_buffers_own_keys_and_preserve_compaction_order() {
        for width in [1, 2, 4, 64] {
            let mut arena = super::RuntimeArena::empty(width, 1);
            let mut keys: Vec<_> = [7, 3, 7, 7, 9]
                .into_iter()
                .flat_map(|word| std::iter::repeat_n(word, width))
                .collect();
            let factors = [1e16, 0.0, 4.0, 0.0, 1.0, 0.0, -1e16, 0.0, 0.0, 0.0];
            // SAFETY: The buffers contain five complete keys and factor
            // pairs. The arena is live and exclusively borrowed for the call.
            let result = unsafe {
                super::api_expansion_from_buffer(
                    std::ptr::from_mut(&mut arena).cast(),
                    keys.as_ptr(),
                    factors.as_ptr(),
                    5,
                )
            };
            keys.fill(0);
            let terms = arena.expansion(result).unwrap();
            assert_eq!(terms.len(), 1);
            assert_eq!(terms[0].key.as_slice(), vec![3; width]);
            assert_eq!(terms[0].factor.numeric_value(), Some(4.0.into()));
            assert!(!arena.failed());
        }
    }

    #[test]
    fn numeric_buffers_accept_empty_inputs_and_reject_invalid_lengths() {
        let mut arena = super::RuntimeArena::empty(2, 1);
        let pointer = std::ptr::from_mut(&mut arena).cast();
        // SAFETY: Empty buffers do not read either pointer.
        let result = unsafe {
            super::api_expansion_from_buffer(pointer, std::ptr::null(), std::ptr::null(), 0)
        };
        assert!(arena.expansion(result).unwrap().is_empty());
        for count in [1, usize::MAX] {
            // SAFETY: Null buffers and overflowing lengths are rejected before
            // any input slice is formed. The live context remains exclusive.
            let result = unsafe {
                super::api_expansion_from_buffer(pointer, std::ptr::null(), std::ptr::null(), count)
            };
            assert_eq!(result, super::INVALID_HANDLE);
            assert!(arena.failed());
            arena.reset(2, 1, RuntimeScalar::Numeric(0.0.into()));
        }
    }

    #[test]
    fn expansion_arithmetic_preserves_reusable_handles_and_symbolic_factors() {
        for width in [1, 2, 4, 64] {
            for symbolic in [false, true] {
                let factor = if symbolic {
                    RuntimeScalar::Symbolic(super::Scalar::parameter(0))
                } else {
                    RuntimeScalar::Numeric(Complex64::new(3.0, -2.0))
                };
                let mut arena = super::RuntimeArena::new(width, 1, factor);
                let key = vec![7; width];
                let pointer = std::ptr::from_mut(&mut arena).cast();
                // SAFETY: The live arena owns scalar zero. The key has its
                // declared width and no arena reference crosses these calls.
                let (original, doubled, scaled, cancelled) = unsafe {
                    let original = super::api_expansion_single(pointer, key.as_ptr(), 0);
                    let doubled = super::api_expansion_add(pointer, original, original);
                    let minus_one = super::api_scalar_constant(pointer, -1.0, 0.0);
                    let scaled = super::api_expansion_scale(pointer, original, minus_one);
                    let cancelled = super::api_expansion_add(pointer, original, scaled);
                    (original, doubled, scaled, cancelled)
                };
                for (id, multiple) in [(original, 1.0), (doubled, 2.0), (scaled, -1.0)] {
                    let terms = arena.expansion(id).unwrap();
                    assert!(terms.iter().all(|term| term.key.as_slice() == key));
                    let expression = terms
                        .iter()
                        .map(|term| term.factor.to_scalar())
                        .reduce(|a, b| a + b)
                        .unwrap();
                    let evaluated = super::Scalar::compile(&[expression])
                        .evaluate(&[0.25])
                        .unwrap()[0];
                    let expected = if symbolic {
                        Complex64::new(0.25, 0.0)
                    } else {
                        Complex64::new(3.0, -2.0)
                    };
                    assert_eq!(evaluated, expected * multiple);
                }
                let zero = arena
                    .expansion(cancelled)
                    .unwrap()
                    .iter()
                    .map(|term| {
                        super::Scalar::compile(&[term.factor.to_scalar()])
                            .evaluate(&[0.25])
                            .unwrap()[0]
                    })
                    .sum::<Complex64>();
                assert_eq!(zero, Complex64::new(0.0, 0.0));
                assert!(!arena.failed());
            }
        }
    }

    #[test]
    fn product_inputs_survive_reentrant_arena_growth() {
        unsafe extern "C" fn product(
            left: *const u64,
            right: *const u64,
            api: *const super::RuntimeApi,
            context: *mut std::ffi::c_void,
        ) -> u64 {
            // SAFETY: The caller supplies keys of the arena's declared width
            // and the matching API. No arena borrow crosses a nested call.
            unsafe {
                let width = (*context.cast::<super::RuntimeArena>()).word_count;
                for _ in 0..256 {
                    ((*api).expansion_empty)(context);
                }
                let key: Vec<_> = (0..width).map(|i| *left.add(i) ^ *right.add(i)).collect();
                let factor = ((*api).scalar_constant)(context, 5.0, 0.0);
                ((*api).expansion_single)(context, key.as_ptr(), factor)
            }
        }
        for width in [1, 2, 4, 64] {
            let mut arena = super::RuntimeArena::new(width, 1, RuntimeScalar::Numeric(2.0.into()));
            let key: Vec<_> = (0..width).map(|index| 4 * index as u64 + 1).collect();
            let pointer = std::ptr::from_mut(&mut arena).cast();
            // SAFETY: All calls use this live arena and its matching vtable.
            // The key remains readable and the scalar and expansion IDs are live.
            let (original, result) = unsafe {
                let original = super::api_expansion_single(pointer, key.as_ptr(), 0);
                let result = super::api_expansion_product(pointer, original, original, product);
                (original, result)
            };
            assert_eq!(arena.expansion(original).unwrap()[0].key.as_slice(), key);
            assert_eq!(
                arena.expansion(original).unwrap()[0].factor.numeric_value(),
                Some(2.0.into())
            );
            assert_eq!(
                arena.expansion(result).unwrap()[0].key.as_slice(),
                vec![0; width]
            );
            assert_eq!(
                arena.expansion(result).unwrap()[0].factor.numeric_value(),
                Some(20.0.into())
            );
            assert!(!arena.failed());
        }
    }

    #[test]
    fn gate_products_reuse_values_without_reusing_row_handles_or_coefficients() {
        use super::{api_expansion_product, push_expansion, RuntimeApi, RuntimeArena};
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn product(
            left: *const u64,
            right: *const u64,
            api: *const RuntimeApi,
            context: *mut std::ffi::c_void,
        ) -> u64 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: The test invokes this callback with two one-word keys,
            // the static runtime vtable and its exclusively borrowed arena.
            unsafe {
                let key = *left ^ *right;
                let scalar = ((*api).scalar_constant)(context, 5.0, 0.0);
                ((*api).expansion_single)(context, &key, scalar)
            }
        }
        let mut arena = RuntimeArena::new(1, 2, RuntimeScalar::Numeric(Complex64::new(0.1, 0.0)));
        arena.gate_memo.keys.push(smallvec![1]);
        for _ in 0..2 {
            let left = push_expansion(
                &mut arena,
                arena_terms(vec![RuntimeTerm {
                    key: vec![1],
                    factor: RuntimeScalar::Numeric(Complex64::new(2.0, 0.0)),
                }]),
            );
            let right = push_expansion(
                &mut arena,
                arena_terms(vec![RuntimeTerm {
                    key: vec![1],
                    factor: RuntimeScalar::Numeric(Complex64::new(3.0, 0.0)),
                }]),
            );
            // SAFETY: The arena is exclusively borrowed for this synchronous
            // call. Both handles are live and the callback has the declared ABI.
            let output = unsafe {
                api_expansion_product(
                    (&mut arena as *mut RuntimeArena).cast(),
                    left,
                    right,
                    product,
                )
            };
            let values = arena.expansion(output).unwrap();
            assert_eq!(values[0].key.as_slice(), &[0]);
            assert_eq!(
                values[0].factor.numeric_value(),
                Some(Complex64::new(30.0, 0.0))
            );
            arena.reset_row();
        }
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        arena.reset(1, 2, RuntimeScalar::Numeric(Complex64::new(0.2, 0.0)));
        assert!(arena.gate_memo.keys.is_empty());
        assert!(arena.gate_memo.products.is_empty());
    }

    unsafe extern "C" fn fixed_stub(
        _keys: *const u64,
        _rows: usize,
        _generator: *const u64,
        _angle: f64,
        _out_keys: *mut u64,
        _out_factors: *mut f64,
        _counts: *mut u32,
    ) -> i32 {
        0
    }

    fn valid_spec() -> CompiledBasisSpec {
        CompiledBasisSpec {
            basis_name: "test".into(),
            file_identity: "test".into(),
            source_hash: [0; 32],
            kind: BasisKind::Custom,
            n_units: 4,
            bits_per_unit: 2,
            state_bits_per_unit: 1,
            word_count: 1,
            max_positions_per_weight: None,
            flags: FLAG_HAS_ACTION,
            dynamic_action: None,
            symbolic_action: None,
            fixed_action: Some(fixed_stub as *const () as usize),
            max_fixed_branches: 2,
            weight: None,
            overlap: None,
            canonical: None,
            keep: None,
            noise_key: None,
            fold: None,
            rotation_sign: None,
        }
    }

    fn try_build(spec: CompiledBasisSpec) -> Result<CompiledBasis, CompiledBasisError> {
        // SAFETY: the only address is `fixed_stub`, a `'static` function with
        // the fixed action ABI. Invalid specs fail before any address is used.
        unsafe { CompiledBasis::try_new(spec) }
    }

    #[test]
    fn try_new_accepts_a_consistent_spec() {
        let basis = try_build(valid_spec()).expect("valid spec");
        assert_eq!(basis.n_units(), 4);
        assert_eq!(basis.word_count(), 1);
    }

    #[test]
    fn emission_consumes_the_selected_handle_and_keeps_symbolic_values_alive() {
        use super::{api_emit_expansion, push_expansion, RuntimeArena};
        let mut arena = RuntimeArena::new(4, 1, RuntimeScalar::Numeric(0.1.into()));
        let original = RuntimeScalar::Symbolic(super::Scalar::parameter(2));
        let selected = push_expansion(
            &mut arena,
            arena_terms(vec![RuntimeTerm {
                key: vec![1, 2, 3, 4],
                factor: original.clone(),
            }]),
        );
        push_expansion(
            &mut arena,
            arena_terms(vec![RuntimeTerm {
                key: vec![4, 3, 2, 1],
                factor: RuntimeScalar::Numeric(7.0.into()),
            }]),
        );
        // SAFETY: Both handles belong to this exclusively borrowed live arena.
        // The selected row is within its declared row count.
        assert_eq!(
            unsafe { api_emit_expansion((&mut arena as *mut RuntimeArena).cast(), 0, selected) },
            0
        );
        let emitted = arena.take_emitted();
        assert!(arena.expansion(selected).is_none());
        drop(arena);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].term.key, vec![1, 2, 3, 4]);
        assert_eq!(emitted[0].term.factor.numeric_value(), None);
        let RuntimeScalar::Symbolic(value) = &emitted[0].term.factor else {
            panic!("expected symbolic emission")
        };
        let program = super::Scalar::compile(std::slice::from_ref(value));
        assert_eq!(
            program.evaluate(&[0.0, 0.0, 0.75]).unwrap(),
            vec![0.75.into()]
        );
    }

    #[test]
    fn try_new_rejects_null_addresses() {
        let mut spec = valid_spec();
        spec.canonical = Some(0);
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::NullAddress("canonical"))
        );
        let mut spec = valid_spec();
        spec.fixed_action = Some(0);
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::NullAddress("fixed_action"))
        );
    }

    #[test]
    fn try_new_rejects_a_wrong_word_count_and_bad_widths() {
        let mut spec = valid_spec();
        spec.word_count = 2;
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::InvalidDimensions)
        );
        let mut spec = valid_spec();
        spec.state_bits_per_unit = 3;
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::InvalidDimensions)
        );
        let mut spec = valid_spec();
        spec.n_units = usize::MAX;
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::InvalidDimensions)
        );
    }

    #[test]
    fn try_new_rejects_a_spec_without_action_or_branch_limit() {
        let mut spec = valid_spec();
        spec.fixed_action = None;
        assert_eq!(try_build(spec).err(), Some(CompiledBasisError::NoAction));
        let mut spec = valid_spec();
        spec.max_fixed_branches = 0;
        assert_eq!(
            try_build(spec).err(),
            Some(CompiledBasisError::ZeroBranchLimit)
        );
    }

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
