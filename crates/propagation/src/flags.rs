//! Commutation flags of the terms for a block of gates.
//!
//! A rotation changes only the terms that do not commute with its generator,
//! and these are often a small part of the operator. The flags of a term show
//! which gates of a block change the term. A gate reads the flags of all terms,
//! and the keys of only the terms that it changes.

use std::sync::Arc;

use crate::prefetch::prefetch;

/// Flags of one term. Bit `i` is set if gate `i` of the block changes the term.
pub(crate) type Flags = u16;

/// Number of gates in a block.
pub(crate) const BLOCK_GATES: usize = Flags::BITS as usize;

/// Flags for each value of one key byte.
struct ByteTable {
    word: usize,
    shift: usize,
    flags: [Flags; 256],
}

/// Commutation masks of the gates in one block, as tables of flags.
///
/// The flags are linear in the key. The flags of the exclusive or of two keys
/// are the exclusive or of their flags. The tables thus give the flags of a key
/// from its bytes. The flags of a new term come from the flags of its source
/// term and the flags of the generator.
pub(crate) struct Block<const W: usize> {
    /// Position of the block in the circuit. It identifies the block in a run.
    index: usize,
    /// Tables of the key bytes that a mask reads.
    tables: Vec<ByteTable>,
}

impl<const W: usize> Block<W> {
    /// Prepares block `index` of the circuit from one mask for each gate.
    ///
    /// Gate `i` changes a key if `popcount(key & masks[i])` is odd. A block has
    /// at most [`BLOCK_GATES`] masks.
    pub(crate) fn new(index: usize, masks: &[[u64; W]]) -> Self {
        let mut tables = Vec::new();
        for (word, byte) in (0..W).flat_map(|word| (0..8).map(move |byte| (word, byte))) {
            let shift = 8 * byte;
            let mut flags = [0; 256];
            for (gate, mask) in masks.iter().enumerate() {
                let mask = (mask[word] >> shift) as u8;
                for bit in (0..8).filter(|bit| mask >> bit & 1 == 1) {
                    flags[1 << bit] |= 1 << gate;
                }
            }
            if flags == [0; 256] {
                continue;
            }
            for value in 1..flags.len() {
                let rest = value & (value - 1);
                flags[value] = flags[rest] ^ flags[value ^ rest];
            }
            tables.push(ByteTable { word, shift, flags });
        }
        Self { index, tables }
    }

    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// Returns the flags of a key.
    #[inline]
    pub(crate) fn flags(&self, key: &[u64; W]) -> Flags {
        self.tables.iter().fold(0, |flags, table| {
            let byte = (key[table.word] >> table.shift) as u8;
            flags ^ table.flags[usize::from(byte)]
        })
    }
}

/// A gate that reads the flags of its block instead of all keys.
pub(crate) struct FlaggedGate<const W: usize> {
    pub(crate) block: Arc<Block<W>>,
    /// Position of the gate in the block, which is its bit in the flags.
    pub(crate) position: usize,
}

/// Adds the rows whose flag for `gate` is set, and prefetches their keys.
#[inline(always)]
fn select_with<K>(flags: &[Flags], gate: usize, keys: &[K], rows: &mut Vec<u32>) {
    let mut rest = [0; 64];
    // A batch has at most 1024 rows.
    for (flags, first) in flags.chunks(64).zip((0u32..).step_by(64)) {
        // A constant length lets the compiler use vector instructions.
        let flags = flags.first_chunk::<64>().unwrap_or_else(|| {
            rest[..flags.len()].copy_from_slice(flags);
            &rest
        });
        let bytes = flags.map(|flags| (flags >> gate & 1) as u8);
        let mut bits = 0;
        for (index, bytes) in bytes.as_chunks::<8>().0.iter().enumerate() {
            // The product puts bit 0 of byte i at bit 56 + i.
            let packed = u64::from_le_bytes(*bytes).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            bits |= packed << (8 * index);
        }
        while bits != 0 {
            let row = first + bits.trailing_zeros();
            prefetch(keys, row as usize);
            rows.push(row);
            bits &= bits - 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
fn select_avx2<K>(flags: &[Flags], gate: usize, keys: &[K], rows: &mut Vec<u32>) {
    select_with(flags, gate, keys, rows);
}

/// Adds the rows whose flag for `gate` is set, and prefetches their keys.
///
/// `flags` and `keys` have one item for each row of a batch.
pub(crate) fn select<K>(flags: &[Flags], gate: usize, keys: &[K], rows: &mut Vec<u32>) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") {
        // SAFETY: The processor has the AVX2 and BMI1 instructions.
        return unsafe { select_avx2(flags, gate, keys, rows) };
    }
    select_with(flags, gate, keys, rows);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns keys or masks. The lowest byte of word 1 is zero in all of them.
    fn words(count: u64, seed: u64) -> Vec<[u64; 3]> {
        let word = |i: u64| {
            (i + seed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29)
        };
        let key = |i: u64| [word(3 * i), word(3 * i + 1) & !0xff, word(3 * i + 2)];
        (0..count).map(key).collect()
    }

    fn is_odd(key: &[u64; 3], mask: &[u64; 3]) -> bool {
        let ones = key.iter().zip(mask).map(|(k, m)| (k & m).count_ones());
        ones.sum::<u32>() % 2 == 1
    }

    #[test]
    fn flags_are_the_parities_for_full_and_short_blocks() {
        for gates in [0, 1, 11, BLOCK_GATES] {
            let masks = words(gates as u64, 1000);
            let block = Block::new(5, &masks);
            assert_eq!(block.index(), 5);
            for key in words(200, 1) {
                let odd = masks.iter().map(|mask| is_odd(&key, mask)).enumerate();
                let expected = odd.fold(0, |all, (gate, odd)| all | Flags::from(odd) << gate);
                assert_eq!(block.flags(&key), expected);
            }
        }
    }

    #[test]
    fn flags_of_a_product_are_the_exclusive_or_of_the_flags() {
        let block = Block::new(0, &words(16, 1000));
        let keys = words(50, 1);
        for (a, b) in keys.iter().zip(&keys[1..]) {
            let product = std::array::from_fn(|word| a[word] ^ b[word]);
            assert_eq!(block.flags(&product), block.flags(a) ^ block.flags(b));
        }
    }

    #[test]
    fn a_selection_returns_the_rows_with_the_flag() {
        let flags: Vec<Flags> = words(203, 7).iter().map(|key| key[0] as Flags).collect();
        for gate in 0..BLOCK_GATES {
            let is_set = |row: &u32| flags[*row as usize] >> gate & 1 == 1;
            let expected: Vec<u32> = (0..203).filter(is_set).collect();
            let (mut rows, mut portable) = (Vec::new(), Vec::new());
            select(&flags, gate, &flags, &mut rows);
            select_with(&flags, gate, &flags, &mut portable);
            assert_eq!((&rows, &portable), (&expected, &expected));
        }
    }
}
