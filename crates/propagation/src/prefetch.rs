//! Cache prefetch and run-time selection of processor instructions.

/// Loads `items[index]` into the cache. An index out of range has no effect.
///
/// The function does nothing on a processor other than x86-64.
#[inline(always)]
pub(crate) fn prefetch<T>(items: &[T], index: usize) {
    #[cfg(target_arch = "x86_64")]
    if let Some(item) = items.get(index) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: The SSE extension is part of the x86-64 baseline, and the
        // pointer comes from a reference. A prefetch does not change memory.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(item).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (items, index);
}

/// Returns bit `i` as the parity of `popcount(keys[i] & mask)`.
///
/// Only the first 64 keys are read.
#[inline(always)]
fn parity_with<const W: usize>(keys: &[[u64; W]], mask: &[u64; W]) -> u64 {
    // Two simple loops let the compiler use vector instructions.
    let mut folded = [0u64; 64];
    for (folded, key) in folded.iter_mut().zip(keys) {
        for word in 0..W {
            *folded ^= key[word] & mask[word];
        }
    }
    let mut bits = 0;
    for (index, folded) in folded.iter().enumerate() {
        bits |= u64::from(folded.count_ones() & 1) << index;
    }
    bits
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn parity_avx2<const W: usize>(keys: &[[u64; W]], mask: &[u64; W]) -> u64 {
    parity_with(keys, mask)
}

/// Returns bit `i` as the parity of `popcount(keys[i] & mask)`.
///
/// Only the first 64 keys are read.
#[inline]
pub(crate) fn parity<const W: usize>(keys: &[[u64; W]], mask: &[u64; W]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
        // SAFETY: The processor has the AVX2 and POPCNT instructions.
        return unsafe { parity_avx2(keys, mask) };
    }
    parity_with(keys, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_versions_give_the_parity() {
        let keys: Vec<[u64; 2]> = (0..64u64).map(|i| [i, i.wrapping_mul(SEED)]).collect();
        let mask = [0b101, 0xffff_0000_0000_0001];
        let expected = (0..64).fold(0, |bits, i| {
            let ones = (keys[i][0] & mask[0]).count_ones() + (keys[i][1] & mask[1]).count_ones();
            bits | u64::from(ones % 2) << i
        });
        assert_eq!(parity_with(&keys, &mask), expected);
        assert_eq!(parity(&keys, &mask), expected);
    }

    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
}
