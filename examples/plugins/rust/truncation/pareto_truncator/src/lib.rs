/// Example propaq truncator plugin, implemented in Rust.
///
/// This plugin uses a joint weight and coefficient score instead of two
/// independent hard cutoffs. Composing WeightTruncator and CoefficientTruncator
/// ANDs two separate thresholds, which cannot express a smooth tradeoff between
/// them. This plugin keeps a term if its coefficient magnitude, discounted by an
/// exponential in its weight, clears a single threshold. The rule is
///
///   keep <=> coeff_magnitude * exp(-alpha * weight) > threshold
///
use std::ffi::{c_char, c_void, CStr};

const PROPAQ_TRUNCATOR_ABI_VERSION: u32 = 1;

struct Ctx {
    threshold: f64,
    alpha: f64,
}

fn parse_field(config: Option<&str>, key: &str, fallback: f64) -> f64 {
    let Some(s) = config else { return fallback };
    let Some(idx) = s.find(key) else {
        return fallback;
    };
    let Some(colon) = s[idx..].find(':') else {
        return fallback;
    };
    let rest = s[idx + colon + 1..].trim_start();
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(rest.len());
    rest[..end].parse().unwrap_or(fallback)
}

fn keep(ctx: &Ctx, weight: u32, coeff_magnitude: f64) -> bool {
    coeff_magnitude * (-ctx.alpha * weight as f64).exp() > ctx.threshold
}

#[no_mangle]
pub extern "C" fn propaq_truncator_abi_version() -> u32 {
    PROPAQ_TRUNCATOR_ABI_VERSION
}

/// Create an owned plugin context from numeric configuration fields.
///
/// Missing or unreadable fields use the defaults shown below.
///
/// # Safety
///
/// A nonnull `config_json` must point to a live, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn propaq_truncator_create(config_json: *const c_char) -> *mut c_void {
    let config = if config_json.is_null() {
        None
    } else {
        // SAFETY: The create contract requires a live NUL-terminated string here.
        unsafe { CStr::from_ptr(config_json) }.to_str().ok()
    };
    let ctx = Box::new(Ctx {
        threshold: parse_field(config, "\"threshold\"", 1e-6),
        alpha: parse_field(config, "\"alpha\"", 0.1),
    });
    Box::into_raw(ctx) as *mut c_void
}

/// Release a context returned by this plugin.
///
/// # Safety
///
/// A nonnull `ctx` must come from this plugin's create function.
/// Release it once, after all calls that borrow it have returned.
#[no_mangle]
pub unsafe extern "C" fn propaq_truncator_destroy(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: The destroy contract transfers this plugin's Box back exactly once.
        drop(unsafe { Box::from_raw(ctx as *mut Ctx) });
    }
}

/// Evaluate one term.
///
/// # Safety
///
/// `ctx` must be a live context from this plugin. Its owner must retain
/// it for the call. Input buffers must be aligned and readable for the
/// declared lengths and remain unchanged for the call.
#[no_mangle]
#[allow(
    clippy::too_many_arguments,
    reason = "the external plugin ABI fixes this signature"
)]
pub unsafe extern "C" fn propaq_truncator_keep(
    ctx: *mut c_void,
    _basis_kind: u32,
    _words: *const u64,
    _n_words: usize,
    _n_units: u32,
    weight: u32,
    coeff_magnitude: f64,
    _layer_index: u32,
    _n_layers: u32,
) -> i32 {
    // SAFETY: The host retains this plugin's context for the whole call.
    keep(unsafe { &*(ctx as *const Ctx) }, weight, coeff_magnitude) as i32
}

/// Evaluate a batch of terms.
///
/// # Safety
///
/// `ctx` must be a live context from this plugin. Its owner must retain
/// it for the call. Input buffers must be aligned and readable for the
/// declared lengths. The output buffer must be aligned and exclusively
/// writable for `n_terms` entries.
/// Pointers used as slices must be nonnull even for an empty batch.
/// The key stride times `n_terms` must fit in `usize`.
#[no_mangle]
#[allow(
    clippy::too_many_arguments,
    reason = "the external plugin ABI fixes this signature"
)]
pub unsafe extern "C" fn propaq_truncator_keep_batch(
    ctx: *mut c_void,
    _basis_kind: u32,
    _words: *const u64,
    _n_words_per_term: usize,
    _n_units: u32,
    weights: *const u32,
    coeff_magnitudes: *const f64,
    _layer_index: u32,
    _n_layers: u32,
    out_keep: *mut u8,
    n_terms: usize,
) -> i32 {
    // SAFETY: The host retains this plugin's context for the whole call.
    let c = unsafe { &*(ctx as *const Ctx) };
    // SAFETY: The batch contract gives a readable aligned array of n_terms entries.
    let weights = unsafe { std::slice::from_raw_parts(weights, n_terms) };
    // SAFETY: The batch contract gives a readable aligned array of n_terms entries.
    let mags = unsafe { std::slice::from_raw_parts(coeff_magnitudes, n_terms) };
    // SAFETY: The batch contract gives exclusive access to the output entries.
    let out = unsafe { std::slice::from_raw_parts_mut(out_keep, n_terms) };
    for ((o, &w), &m) in out.iter_mut().zip(weights).zip(mags) {
        *o = keep(c, w, m) as u8;
    }
    0
}
