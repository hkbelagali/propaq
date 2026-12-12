/// Example propaq noise plugin, implemented in Rust.
///
/// Per-qubit damping, only the units named by a bitmask are noisy, and a term is
/// damped once for each noisy unit it acts on non-trivially.
///
///   damping_factor = exp(-damping * |support(term) & mask|)
///
/// It declares PROPAQ_DEPENDS_KEY since it needs the entire term's representation
///
use std::ffi::{c_char, c_void, CStr};

const PROPAQ_NOISE_ABI_VERSION: u32 = 1;

const PROPAQ_DEPENDS_KEY: u32 = 1 << 0;

struct Ctx {
    damping: f64,
    mask: u64,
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

fn parse_mask(config: Option<&str>, key: &str, fallback: u64) -> u64 {
    let Some(s) = config else { return fallback };
    let Some(idx) = s.find(key) else {
        return fallback;
    };
    let Some(colon) = s[idx..].find(':') else {
        return fallback;
    };
    let rest = s[idx + colon + 1..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().unwrap_or(fallback)
}

/// The key slice, or empty when propaq passed NULL because this plugin did not
/// declare PROPAQ_DEPENDS_KEY.
///
/// # Safety
///
/// A nonnull pointer must remain readable and aligned for `n` words
/// throughout the returned borrow.
unsafe fn words_of<'a>(words: *const u64, n: usize) -> &'a [u64] {
    if words.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: The caller keeps these n words readable and aligned for the borrow.
        unsafe { std::slice::from_raw_parts(words, n) }
    }
}

fn masked_support(ctx: &Ctx, words: &[u64], n_units: u32) -> u32 {
    let limit = n_units.min(64);
    let mut count = 0;
    for q in 0..limit {
        if (ctx.mask >> q) & 1 == 0 {
            continue;
        }
        let bit = 2 * q as usize;
        let word = bit / 64;
        if word >= words.len() {
            break;
        }
        if (words[word] >> (bit % 64)) & 3 != 0 {
            count += 1;
        }
    }
    count
}

fn factor(ctx: &Ctx, words: &[u64], n_units: u32) -> f64 {
    (-ctx.damping * masked_support(ctx, words, n_units) as f64).exp()
}

#[no_mangle]
pub extern "C" fn propaq_noise_abi_version() -> u32 {
    PROPAQ_NOISE_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn propaq_noise_depends() -> u32 {
    PROPAQ_DEPENDS_KEY
}

/// Create an owned plugin context from numeric configuration fields.
///
/// Missing or unreadable fields use the defaults shown below.
///
/// # Safety
///
/// A nonnull `config_json` must point to a live, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn propaq_noise_create(config_json: *const c_char) -> *mut c_void {
    let config = if config_json.is_null() {
        None
    } else {
        // SAFETY: The create contract requires a live NUL-terminated string here.
        unsafe { CStr::from_ptr(config_json) }.to_str().ok()
    };
    let ctx = Box::new(Ctx {
        damping: parse_field(config, "\"damping\"", 0.001),
        mask: parse_mask(config, "\"mask\"", u64::MAX),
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
pub unsafe extern "C" fn propaq_noise_destroy(ctx: *mut c_void) {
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
pub unsafe extern "C" fn propaq_noise_factor(
    ctx: *mut c_void,
    _basis_kind: u32,
    words: *const u64,
    n_words: usize,
    n_units: u32,
    _weight: u32,
    _layer_index: u32,
    _n_layers: u32,
) -> f64 {
    // SAFETY: The host retains this plugin's context for the whole call.
    let c = unsafe { &*(ctx as *const Ctx) };
    // SAFETY: The host provides live key words for the declared stride and row count.
    factor(c, unsafe { words_of(words, n_words) }, n_units)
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
pub unsafe extern "C" fn propaq_noise_factor_batch(
    ctx: *mut c_void,
    _basis_kind: u32,
    words: *const u64,
    n_words_per_term: usize,
    n_units: u32,
    _weights: *const u32,
    _layer_index: u32,
    _n_layers: u32,
    out: *mut f64,
    n_terms: usize,
) -> i32 {
    // SAFETY: The host retains this plugin's context for the whole call.
    let c = unsafe { &*(ctx as *const Ctx) };
    // SAFETY: The host provides live key words for the declared stride and row count.
    let all = unsafe { words_of(words, n_words_per_term * n_terms) };
    // SAFETY: The batch contract gives exclusive access to the output entries.
    let out = unsafe { std::slice::from_raw_parts_mut(out, n_terms) };
    for (i, o) in out.iter_mut().enumerate() {
        *o = factor(
            c,
            &all[i * n_words_per_term..(i + 1) * n_words_per_term],
            n_units,
        );
    }
    0
}
