//! Hash of a fixed-width key.

/// Odd constants with well mixed bits, from the binary expansion of pi.
const SEED: u64 = 0x243f_6a88_85a3_08d3;
const MULTIPLIER: u64 = 0x1319_8a2e_0370_7345;

/// Position of the lowest bit that selects a partition. The table in a
/// partition uses the lowest bits and the seven highest bits.
const PARTITION_SHIFT: u32 = 40;

/// Hashes a key with one folded 128-bit product for each word.
///
/// The folded product is the mixing step of wyhash by Wang Yi.
#[inline]
pub(crate) fn hash<const W: usize>(key: &[u64; W]) -> u64 {
    let fold = |a: u64, b: u64| {
        let product = u128::from(a) * u128::from(b);
        product as u64 ^ (product >> 64) as u64
    };
    let state = key
        .iter()
        .fold(SEED, |state, word| fold(state ^ word, MULTIPLIER));
    fold(state ^ SEED, MULTIPLIER)
}

/// Returns the partition of a hash. `partitions` is a power of two.
#[inline]
pub(crate) fn owner(hash: u64, partitions: usize) -> usize {
    (hash >> PARTITION_SHIFT) as usize & (partitions - 1)
}
