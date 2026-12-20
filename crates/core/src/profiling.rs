//! Callback counts for diagnostic builds. Default builds contain no counters.

use std::cell::Cell;

/// Runtime callback names in the order used by [`callback_counts`].
pub const CALLBACK_NAMES: [&str; 24] = [
    "scalar_constant",
    "scalar_parameter",
    "scalar_add",
    "scalar_mul",
    "scalar_div",
    "scalar_conj",
    "scalar_sin",
    "scalar_cos",
    "scalar_sqrt",
    "scalar_powi",
    "scalar_component",
    "expansion_empty",
    "expansion_single",
    "expansion_add",
    "expansion_scale",
    "expansion_product",
    "expansion_adjoint",
    "emit_expansion",
    "scalar_real_part",
    "scalar_imag_part",
    "fail",
    "expansion_from_buffer",
    "product_kernel",
    "adjoint_kernel",
];

thread_local! {
    static COUNTS: [Cell<u64>; CALLBACK_NAMES.len()] = std::array::from_fn(|_| Cell::new(0));
}

pub(crate) fn count(index: usize) {
    COUNTS.with(|counts| counts[index].set(counts[index].get().saturating_add(1)));
}

/// Clear counts on the calling thread. Other threads are unchanged.
pub fn reset_callback_counts() {
    COUNTS.with(|counts| counts.iter().for_each(|count| count.set(0)));
}

/// Return counts on the calling thread without clearing them.
pub fn callback_counts() -> [u64; CALLBACK_NAMES.len()] {
    COUNTS.with(|counts| std::array::from_fn(|index| counts[index].get()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn counts_are_local_to_each_thread() {
        super::reset_callback_counts();
        super::count(2);
        assert_eq!(super::callback_counts()[2], 1);
        std::thread::spawn(|| {
            assert_eq!(super::callback_counts()[2], 0);
            super::count(2);
            super::reset_callback_counts();
            assert_eq!(super::callback_counts()[2], 0);
        })
        .join()
        .unwrap();
        assert_eq!(super::callback_counts()[2], 1);
        super::reset_callback_counts();
    }
}
