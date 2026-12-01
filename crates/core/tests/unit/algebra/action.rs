use super::{add, product, term, Mask, Term};
use num_complex::Complex64;

fn words(seed: u64) -> [u64; 4] {
    let mut value = seed;
    std::array::from_fn(|_| {
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        value
    })
}

fn reference_slice(mask: Mask<4>, start: usize, stop: usize, step: usize) -> Mask<4> {
    let mut result = [0; 4];
    for (out, position) in (start..stop).step_by(step).enumerate() {
        result[out / 64] |= (mask.bit(position as i64) as u64) << (out % 64);
    }
    Mask::new(result, stop.saturating_sub(start).div_ceil(step))
}

#[test]
fn slices_match_bit_reference_at_every_width() {
    for width in 0..=256 {
        let mask = Mask::new(words(17 + width as u64), width);
        for start in [0, 1, 31, 32, 63, 64, 65, 127].map(|i| i.min(width)) {
            for stop in [start, width / 2, width].map(|i| i.max(start)) {
                for step in [1, 2, 3, 7] {
                    let actual = mask.slice(start as i64, stop as i64, step as i64);
                    let expected = reference_slice(mask, start, stop, step);
                    assert_eq!(actual.words, expected.words);
                    assert_eq!(actual.n_bits, expected.n_bits);
                }
            }
        }
    }
}

#[test]
fn interleave_matches_bit_reference_and_slices() {
    for width in 0..=128 {
        let a = Mask::new(words(391 + width as u64), width);
        let b = Mask::new(words(928 + width as u64), width);
        let combined = a.interleave(b);
        for i in 0..width {
            assert_eq!(combined.bit(2 * i as i64), a.bit(i as i64));
            assert_eq!(combined.bit(2 * i as i64 + 1), b.bit(i as i64));
        }
        assert_eq!(combined.n_bits, width * 2);
        assert_eq!(combined.slice(0, (width * 2) as i64, 2).words, a.words);
        assert_eq!(combined.slice(1, (width * 2) as i64, 2).words, b.words);
    }
}

#[test]
fn strided_counts_match_packed_slices() {
    for width in 0..=256 {
        let mask = Mask::new(words(717 + width as u64), width);
        for start in [-300, -65, -1, 0, 1, 2, 31, 64, 65, 128, 256, 300] {
            for step in [1, 2, 3, 7] {
                assert_eq!(
                    mask.count_stride(start, step),
                    mask.slice(start, width as i64, step).count()
                );
                assert_eq!(
                    mask.any_stride(start, step),
                    mask.slice(start, width as i64, step).any()
                );
            }
        }
    }
}

#[test]
fn prefix_parity_carries_across_words_and_masks_padding() {
    for width in 0..=256 {
        let mask = Mask::new(words(191 + width as u64), width);
        let prefix = mask.prefix_parity();
        let mut parity = 0;
        for i in 0..width {
            assert_eq!(prefix.bit(i as i64), parity);
            parity ^= mask.bit(i as i64);
        }
        for i in width..256 {
            assert_eq!((prefix.words[i / 64] >> (i % 64)) & 1, 0);
        }
    }
}

#[test]
fn bitwise_operations_and_shifts_preserve_zero_padding() {
    for width in 0..=256 {
        let a = Mask::new(words(91 + width as u64), width);
        let b = Mask::new(words(302 + width as u64), width);
        assert_eq!(
            a.and(b).words,
            std::array::from_fn(|i| a.words[i] & b.words[i])
        );
        assert_eq!(
            a.or(b).words,
            std::array::from_fn(|i| a.words[i] | b.words[i])
        );
        assert_eq!(
            a.xor(b).words,
            std::array::from_fn(|i| a.words[i] ^ b.words[i])
        );
        for count in [0, 1, 31, 32, 63, 64, 65, 128, 256] {
            for left in [true, false] {
                let mut expected = [0; 4];
                for position in 0..width {
                    let source = if left {
                        position.checked_sub(count)
                    } else {
                        Some(position + count)
                    };
                    if let Some(source) = source.filter(|&i| i < width) {
                        expected[position / 64] |= (a.bit(source as i64) as u64) << (position % 64);
                    }
                }
                let shifted = a.shift(count as i64, left);
                assert_eq!(shifted.words, expected);
                assert_eq!(shifted.n_bits, width);
            }
        }
    }
}

#[test]
fn large_expansions_merge_and_cancel_with_a_reused_index() {
    let make = |key| Term {
        bits: Mask::<1>::scalar(key, 10),
        n_units: 5,
    };
    let lhs = (0..96)
        .map(|i| (make(i), Complex64::new(1.0, 0.0)))
        .collect();
    let rhs = (0..96)
        .map(|i| {
            (
                make(i),
                Complex64::new(if i % 2 == 0 { -1.0 } else { 2.0 }, 0.0),
            )
        })
        .collect();
    let combined = add(lhs, rhs);
    assert_eq!(combined.len(), 48);
    assert!(combined
        .iter()
        .all(|(key, c)| key.bits.words[0] % 2 == 1 && *c == Complex64::new(3.0, 0.0)));
    let lhs = (0..64)
        .map(|i| (make(i), Complex64::new(1.0, 0.0)))
        .collect();
    let rhs = (0..64)
        .map(|i| (make(i), Complex64::new(1.0, 0.0)))
        .collect();
    let output = product(lhs, rhs, |a, b| {
        term(make((a.bits.words[0] ^ b.bits.words[0]) as i64))
    });
    assert_eq!(output.len(), 64);
    assert!(output.iter().all(|(_, c)| *c == Complex64::new(64.0, 0.0)));
}
