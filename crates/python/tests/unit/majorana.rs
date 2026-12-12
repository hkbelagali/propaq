use super::*;

fn mon(bits: u64, n_modes: usize) -> MajoranaMonomial {
    let modes = Bitset::from_le_bytes(&bits.to_le_bytes());
    let (weight, p) = MajoranaMonomial::weight_and_p_for(&modes, n_modes);
    MajoranaMonomial {
        modes,
        n_modes,
        is_number_preserving: true,
        weight,
        p,
    }
}

fn mon_bits(bits: Vec<u64>, n_modes: usize) -> MajoranaMonomial {
    let modes = Bitset::from_words(bits);
    let (weight, p) = MajoranaMonomial::weight_and_p_for(&modes, n_modes);
    MajoranaMonomial {
        modes,
        n_modes,
        is_number_preserving: true,
        weight,
        p,
    }
}

fn diag_state(bits: u64) -> Bitset {
    Bitset::from_le_bytes(&bits.to_le_bytes())
}

#[test]
fn weight_identity() {
    assert_eq!(mon(0, 8).weight, 0);
}

#[test]
fn weight_single_gamma() {
    assert_eq!(mon(0b01, 8).weight, 1);
}

#[test]
fn weight_number_operator() {
    assert_eq!(mon(0b11, 8).weight, 1);
}

#[test]
fn weight_four_x_modes() {
    assert_eq!(mon(0b0101_0101, 8).weight, 4);
}

#[test]
fn weight_large_n_modes() {
    assert_eq!(mon(0b01, 128).weight, 1);
}

#[test]
fn weight_multi_word_mode() {
    let m = mon_bits(vec![0u64, 1u64], 128);
    assert_eq!(m.weight, 33);
}

#[test]
fn trace_identity_any_diag_state() {
    let m = mon(0, 8);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0)), 1.0);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0b1111)), 1.0);
}

#[test]
fn trace_unpaired_mode_is_zero() {
    let m = mon(0b01, 8);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0)), 0.0);
    assert_eq!(m.trace_diag_state_impl(&diag_state(1)), 0.0);
}

#[test]
fn trace_site0_empty_diag_state() {
    assert_eq!(mon(0b11, 8).trace_diag_state_impl(&diag_state(0)), -1.0);
}

#[test]
fn trace_site0_occupied_diag_state() {
    assert_eq!(mon(0b11, 8).trace_diag_state_impl(&diag_state(1)), 1.0);
}

#[test]
fn trace_two_sites_all_combinations() {
    let m = mon(0b1111, 8);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0b00)), -1.0);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0b01)), 1.0);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0b10)), 1.0);
    assert_eq!(m.trace_diag_state_impl(&diag_state(0b11)), -1.0);
}

fn assert_weight_and_p_correct(result: &MajoranaMonomial) {
    let expected_weight = MajoranaMonomial::compute_weight_for(&result.modes, result.n_modes);
    assert_eq!(
        result.weight, expected_weight,
        "weight mismatch for modes={:?}",
        result.modes
    );
    let (_, expected_p) = MajoranaMonomial::weight_and_p_for(&result.modes, result.n_modes);
    assert_eq!(
        result.p, expected_p,
        "p drifted for modes={:?}",
        result.modes
    );
}

#[test]
fn matmul_identity_on_left() {
    let identity = mon(0, 8);
    let m = mon(0b0011, 8);
    let (phase, result) = identity.matmul_internal(&m);
    assert!((phase - Complex64::new(1.0, 0.0)).norm() < 1e-10);
    assert_eq!(result.modes, m.modes);
    assert_weight_and_p_correct(&result);
}

#[test]
fn matmul_identity_on_right() {
    let m = mon(0b0011, 8);
    let identity = mon(0, 8);
    let (phase, result) = m.matmul_internal(&identity);
    assert!((phase - Complex64::new(1.0, 0.0)).norm() < 1e-10);
    assert_eq!(result.modes, m.modes);
    assert_weight_and_p_correct(&result);
}

#[test]
fn matmul_self_is_identity() {
    let m = mon(0b0111, 8);
    let (phase, result) = m.matmul_internal(&m);
    assert!((phase - Complex64::new(1.0, 0.0)).norm() < 1e-10);
    assert!(result.modes.is_zero());
    assert_weight_and_p_correct(&result);
}

#[test]
fn matmul_disjoint_phase_is_minus_one() {
    let a = mon(0b0011, 8);
    let b = mon(0b1100, 8);
    let (phase, result) = a.matmul_internal(&b);
    assert!((phase - Complex64::new(-1.0, 0.0)).norm() < 1e-10);
    assert_eq!(result.modes.count_ones(), 4);
    assert_weight_and_p_correct(&result);
}

#[test]
fn commutes_with_itself() {
    let m = mon(0b0011, 8);
    assert!(m.commutes_with_impl(&m));
}

#[test]
fn commutes_disjoint_even_lengths() {
    let a = mon(0b0011, 8);
    let b = mon(0b1100, 8);
    assert!(a.commutes_with_impl(&b));
}

#[test]
fn anticommutes_single_overlap_even_lengths() {
    let a = mon(0b0011, 8);
    let b = mon(0b0110, 8);
    assert!(!a.commutes_with_impl(&b));
}

#[test]
fn commutes_single_modes_disjoint() {
    let a = mon(0b0001, 8);
    let b = mon(0b0010, 8);
    assert!(!a.commutes_with_impl(&b));
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn random_bitset(rng: &mut Rng, n_modes: usize) -> Bitset {
    let n_words = n_modes.div_ceil(64);
    let mut words: Vec<u64> = (0..n_words).map(|_| rng.next_u64()).collect();
    let rem = n_modes % 64;
    if rem != 0 {
        let mask = (1u64 << rem) - 1;
        *words.last_mut().unwrap() &= mask;
    }
    Bitset::from_words(words)
}

fn random_mon(rng: &mut Rng, n_modes: usize) -> MajoranaMonomial {
    let modes = random_bitset(rng, n_modes);
    let (weight, p) = MajoranaMonomial::weight_and_p_for(&modes, n_modes);
    MajoranaMonomial {
        modes,
        n_modes,
        is_number_preserving: true,
        weight,
        p,
    }
}

#[test]
fn weight_matches_reference_exhaustive_small() {
    for n_qubits in 1usize..=6 {
        let n_modes = 2 * n_qubits;
        let space = 1u64 << n_modes;
        let stride = (space / 37).max(1);
        for a_bits in 0..space {
            let a = mon(a_bits, n_modes);
            let mut b_bits = 0u64;
            while b_bits < space {
                let b = mon(b_bits, n_modes);
                let (_, result) = a.matmul_internal(&b);
                assert_weight_and_p_correct(&result);
                b_bits += stride;
            }
        }
    }
}

#[test]
fn weight_matches_reference_randomized_multiword() {
    let mut rng = Rng(0xC0FFEE_D15EA5E5);
    for &n_qubits in &[30usize, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 200] {
        let n_modes = 2 * n_qubits;
        for _ in 0..300 {
            let a = random_mon(&mut rng, n_modes);
            let b = random_mon(&mut rng, n_modes);
            let (_, result) = a.matmul_internal(&b);
            assert_weight_and_p_correct(&result);
        }
    }
}

#[test]
fn weight_and_p_no_drift_over_chained_updates() {
    // Simulates a term being multiplied by 200 successive gate
    // generators in sequence, checking after every step that neither
    // the incrementally-tracked weight nor the cached `p` has drifted
    // from a full from-scratch recomputation.
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for &n_qubits in &[8usize, 33, 65, 128] {
        let n_modes = 2 * n_qubits;
        let mut term = random_mon(&mut rng, n_modes);
        for _ in 0..200 {
            let generator = random_mon(&mut rng, n_modes);
            let (_, next) = generator.matmul_internal(&term);
            assert_weight_and_p_correct(&next);
            term = next;
        }
    }
}

// These tests verify that `MajoranaMonomial` methods call the traced program. The tests below
// check that program against a reference that sorts the mode lists by hand.

fn mode_list(bits: u64, n_modes: usize) -> Vec<usize> {
    (0..n_modes).filter(|&i| (bits >> i) & 1 == 1).collect()
}

/// The exponent e of the phase i^e in `A * B = i^e * C`, with A, B, C the Hermitian
/// monomials. A Hermitian monomial of length l is i^r * (gamma_i1 ... gamma_il),
/// with r = 0 for l mod 4 in {0, 1} and r = 1 otherwise.
fn reference_product(a: &[usize], b: &[usize]) -> (i32, Vec<usize>) {
    let r = |l: usize| -> i32 { i32::from(!matches!(l % 4, 0 | 1)) };
    let mut result: Vec<usize> = a.to_vec();
    let mut swaps = 0usize;
    for &g in b {
        // Move g from the right end to its place. Each larger element is one swap.
        swaps += result.iter().filter(|&&m| m > g).count();
        match result.binary_search(&g) {
            Ok(pos) => {
                result.remove(pos);
            }
            Err(pos) => result.insert(pos, g),
        }
    }
    let e = (r(a.len()) + r(b.len()) - r(result.len()) + 2 * (swaps as i32)).rem_euclid(4);
    (e, result)
}

fn check_against_reference(a: &MajoranaMonomial, b: &MajoranaMonomial) {
    let la = mode_list(a.modes.as_words().first().copied().unwrap_or(0), a.n_modes);
    let lb = mode_list(b.modes.as_words().first().copied().unwrap_or(0), b.n_modes);
    let (e, lr) = reference_product(&la, &lb);
    let (phase, result) = a.matmul_internal(b);
    let expected = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(0.0, -1.0),
    ][e as usize];
    assert!(
        (phase - expected).norm() < 1e-12,
        "phase for {la:?} * {lb:?}"
    );
    assert_eq!(
        mode_list(
            result.modes.as_words().first().copied().unwrap_or(0),
            a.n_modes
        ),
        lr
    );
    assert_weight_and_p_correct(&result);
    // Two monomials commute when `a * b = b * a`. That means equal phases.
    let (phase_ba, _) = b.matmul_internal(a);
    assert_eq!(a.commutes_with_impl(b), (phase - phase_ba).norm() < 1e-12);
}

#[test]
fn methods_match_reference_exhaustive_4_sites() {
    let n_modes: usize = 8;
    for a_bits in 0..(1u64 << n_modes) {
        for b_bits in 0..(1u64 << n_modes) {
            check_against_reference(&mon(a_bits, n_modes), &mon(b_bits, n_modes));
        }
    }
}

#[test]
fn trace_matches_reference_exhaustive_3_sites() {
    let n_modes: usize = 6;
    for bits in 0..(1u64 << n_modes) {
        let m = mon(bits, n_modes);
        for state in 0u64..8 {
            // Diagonal only if every site has both modes or none. Then the trace is
            // i^(pairs/2 rounded) times the product of (2 n_k - 1) over occupied sites.
            let paired = (0..3).all(|k| ((bits >> (2 * k)) & 1) == ((bits >> (2 * k + 1)) & 1));
            let expected = if paired {
                let occupied: Vec<usize> = (0..3).filter(|&k| (bits >> (2 * k)) & 1 == 1).collect();
                let product: i32 = occupied
                    .iter()
                    .map(|&k| 2 * ((state >> k) & 1) as i32 - 1)
                    .product();
                let sign = if (occupied.len() / 2).is_multiple_of(2) {
                    1
                } else {
                    -1
                };
                f64::from(sign * product)
            } else {
                0.0
            };
            assert_eq!(
                m.trace_diag_state_impl(&diag_state(state)),
                expected,
                "bits={bits:#b} state={state}"
            );
        }
    }
}

#[test]
fn methods_match_reference_across_two_words() {
    // 70 sites = 140 modes = 3 words. Test with modes on both sides of word borders.
    let n_modes: usize = 140;
    let mk = |modes: &[usize]| {
        let mut words = vec![0u64; n_modes.div_ceil(64)];
        for &m in modes {
            words[m / 64] |= 1u64 << (m % 64);
        }
        let bits = Bitset::from_words(words);
        let (weight, p) = MajoranaMonomial::weight_and_p_for(&bits, n_modes);
        MajoranaMonomial {
            modes: bits,
            n_modes,
            is_number_preserving: false,
            weight,
            p,
        }
    };
    let a = mk(&[3, 64, 130]);
    let b = mk(&[3, 63, 65, 139]);
    let (phase, result) = a.matmul_internal(&b);
    let (e, expected) = reference_product(&[3, 64, 130], &[3, 63, 65, 139]);
    let table = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][e as usize];
    assert!((phase - Complex64::new(table.0, table.1)).norm() < 1e-12);
    let got: Vec<usize> = (0..n_modes).filter(|&i| result.modes.bit(i) != 0).collect();
    assert_eq!(got, expected);
    assert_weight_and_p_correct(&result);
}

#[test]
fn codec_planes_round_trip_and_sparse_weight() {
    let mut rng = Rng(0xFEED_FACE_C0FF_EE00);
    for &n_qubits in &[3usize, 33, 64, 100] {
        let n_modes = 2 * n_qubits;
        let stride = MajoranaCodec::stride_words(n_modes);
        for _ in 0..50 {
            let m = random_mon(&mut rng, n_modes);
            let mut g0 = vec![0u64; stride];
            let mut g1 = vec![0u64; stride];
            MajoranaCodec::term_into_planes(&m, n_modes, [&mut g0, &mut g1]);
            let back = MajoranaCodec::term_from_planes([&g0, &g1], n_modes);
            assert!(back == m);
            assert_eq!(back.weight, m.weight);
            assert_eq!(back.p, m.p);
            let plane_span = stride * 64;
            let mut row: Vec<Position> = Vec::new();
            propaq_core::storage::sparse::encode_planes_into([&g0, &g1], plane_span, &mut row);
            assert_eq!(
                MajoranaCodec::weight_sparse(&row, plane_span, n_modes),
                m.weight
            );
        }
    }
}
