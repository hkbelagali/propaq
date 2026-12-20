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
