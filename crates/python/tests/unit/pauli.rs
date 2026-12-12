use super::*;
fn pauli(x: u64, z: u64, n: usize) -> PauliString {
    let xb = Bitset::from_le_bytes(&x.to_le_bytes());
    let zb = Bitset::from_le_bytes(&z.to_le_bytes());
    let weight = (&xb | &zb).count_ones();
    PauliString {
        x: xb,
        z: zb,
        n_qubits: n,
        weight,
    }
}

impl PauliString {
    fn x_word(&self) -> u64 {
        self.x.as_words().first().copied().unwrap_or(0)
    }
    fn z_word(&self) -> u64 {
        self.z.as_words().first().copied().unwrap_or(0)
    }
}

fn diag_state(bits: u64) -> Bitset {
    Bitset::from_le_bytes(&bits.to_le_bytes())
}

#[test]
fn identity_weight_zero() {
    assert_eq!(pauli(0, 0, 4).weight, 0);
}

#[test]
fn single_x_weight_one() {
    assert_eq!(pauli(0b01, 0, 4).weight, 1);
}

#[test]
fn single_z_weight_one() {
    assert_eq!(pauli(0, 0b01, 4).weight, 1);
}

#[test]
fn single_y_weight_one() {
    assert_eq!(pauli(0b01, 0b01, 4).weight, 1);
}

#[test]
fn identity_commutes_with_everything() {
    let id = pauli(0, 0, 4);
    let x = pauli(0b01, 0, 4);
    assert!(id.commutes_with_impl(&x));
    assert!(x.commutes_with_impl(&id));
}

#[test]
fn x_commutes_with_itself() {
    let x = pauli(0b01, 0, 4);
    assert!(x.commutes_with_impl(&x));
}

#[test]
fn x_anticommutes_z_same_qubit() {
    let x = pauli(0b01, 0, 4);
    let z = pauli(0, 0b01, 4);
    assert!(!x.commutes_with_impl(&z));
}

#[test]
fn x0_commutes_z1_different_qubits() {
    let x0 = pauli(0b01, 0, 4);
    let z1 = pauli(0, 0b10, 4);
    assert!(x0.commutes_with_impl(&z1));
}

#[test]
fn matmul_x_times_x_is_identity() {
    let x = pauli(0b01, 0, 4);
    let (phase, result) = x.matmul_impl(&x);
    assert!((phase - Complex64::new(1.0, 0.0)).norm() < 1e-10);
    assert_eq!(result.weight, 0);
}

#[test]
fn matmul_x_times_z_gives_y_with_phase() {
    let x = pauli(0b01, 0, 4);
    let z = pauli(0, 0b01, 4);
    let (phase, result) = x.matmul_impl(&z);
    assert!((phase - Complex64::new(0.0, -1.0)).norm() < 1e-10);
    assert_eq!(result.weight, 1);
}

#[test]
fn trace_identity_is_one() {
    assert_eq!(pauli(0, 0, 4).trace_diag_state_impl(&diag_state(0)), 1.0);
}

#[test]
fn trace_x_is_zero() {
    assert_eq!(pauli(0b01, 0, 4).trace_diag_state_impl(&diag_state(0)), 0.0);
}

#[test]
fn trace_z0_empty_state() {
    assert_eq!(
        pauli(0, 0b01, 4).trace_diag_state_impl(&diag_state(0b00)),
        1.0
    );
}

#[test]
fn trace_z0_occupied_state() {
    assert_eq!(
        pauli(0, 0b01, 4).trace_diag_state_impl(&diag_state(0b01)),
        -1.0
    );
}

#[test]
fn trace_zz_all_combinations() {
    let zz = pauli(0, 0b11, 4);
    assert_eq!(zz.trace_diag_state_impl(&diag_state(0b00)), 1.0);
    assert_eq!(zz.trace_diag_state_impl(&diag_state(0b01)), -1.0);
    assert_eq!(zz.trace_diag_state_impl(&diag_state(0b10)), -1.0);
    assert_eq!(zz.trace_diag_state_impl(&diag_state(0b11)), 1.0);
}

/// A 2x2 complex matrix, row-major.
type Mat = [Complex64; 4];

/// The single-qubit Pauli matrix uses bits `(x, z)`. Values 00, 01, 10, and 11 encode I, X, Z, and Y.
fn single(x: bool, z: bool) -> Mat {
    let (o, l, i) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
    );
    match (x, z) {
        (false, false) => [l, o, o, l],
        (true, false) => [o, l, l, o],
        (false, true) => [l, o, o, -l],
        (true, true) => [o, -i, i, o],
    }
}

fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// The factor `c` with `a * b = c * pauli(x, z)`, found by matrix algebra.
fn single_product(a: (bool, bool), b: (bool, bool)) -> (Complex64, (bool, bool)) {
    let prod = mat_mul(&single(a.0, a.1), &single(b.0, b.1));
    let rx = a.0 ^ b.0;
    let rz = a.1 ^ b.1;
    let target = single(rx, rz);
    // Divide at the first non-zero entry of the target matrix.
    let k = (0..4).find(|&k| target[k].norm() > 0.5).unwrap();
    let c = prod[k] / target[k];
    (c, (rx, rz))
}

fn bit(v: u64, q: usize) -> bool {
    (v >> q) & 1 == 1
}

/// Checks `commutes_with_impl`, `matmul_impl` and `trace_diag_state_impl` against
/// matrix algebra, one qubit at a time. These methods call the traced program,
/// so this test is the check of that program against an independent oracle.
fn assert_matches_matrices(a: &PauliString, b: &PauliString, n: usize) {
    let mut phase = Complex64::new(1.0, 0.0);
    let mut anti = 0;
    let (mut rx, mut rz) = (0u64, 0u64);
    for q in 0..n {
        let qa = (bit(a.x_word(), q), bit(a.z_word(), q));
        let qb = (bit(b.x_word(), q), bit(b.z_word(), q));
        let (c, (x, z)) = single_product(qa, qb);
        let (c_rev, _) = single_product(qb, qa);
        if (c - c_rev).norm() > 1e-12 {
            anti += 1;
        }
        phase *= c;
        rx |= (x as u64) << q;
        rz |= (z as u64) << q;
    }
    assert_eq!(a.commutes_with_impl(b), anti % 2 == 0, "commutes");
    let (got_phase, got) = a.matmul_impl(b);
    assert!((got_phase - phase).norm() < 1e-12, "phase");
    assert_eq!(got.x_word(), rx, "product x");
    assert_eq!(got.z_word(), rz, "product z");
    assert_eq!(got.weight, (rx | rz).count_ones(), "product weight");
    for state in 0u64..16 {
        let expected = if a.x_word() != 0 {
            0.0
        } else if (a.z_word() & state).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        assert_eq!(
            a.trace_diag_state_impl(&diag_state(state)),
            expected,
            "trace"
        );
    }
}

#[test]
fn methods_match_matrix_algebra_exhaustive_3_qubit() {
    for xa in 0u64..8 {
        for za in 0u64..8 {
            for xb in 0u64..8 {
                for zb in 0u64..8 {
                    assert_matches_matrices(&pauli(xa, za, 3), &pauli(xb, zb, 3), 3);
                }
            }
        }
    }
}

#[test]
fn methods_match_matrix_algebra_four_qubit_sample() {
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed & 0xF
    };
    for _ in 0..500 {
        let (xa, za, xb, zb) = (next(), next(), next(), next());
        assert_matches_matrices(&pauli(xa, za, 4), &pauli(xb, zb, 4), 4);
    }
}

#[test]
fn matmul_works_across_two_words() {
    // 40 qubits need 80 interleaved bits, so the key spans two words.
    let a = pauli(1u64 << 39, 0, 40);
    let b = pauli(0, 1u64 << 39, 40);
    assert!(!a.commutes_with_impl(&b));
    let (phase, result) = a.matmul_impl(&b);
    assert!((phase - Complex64::new(0.0, -1.0)).norm() < 1e-12);
    assert_eq!(result.x_word(), 1u64 << 39);
    assert_eq!(result.z_word(), 1u64 << 39);
    assert_eq!(result.weight, 1);
}

#[test]
fn codec_planes_round_trip() {
    let term = pauli(0b1010, 0b0110, 4);
    let mut x = [0u64; 1];
    let mut z = [0u64; 1];
    PauliCodec::term_into_planes(&term, 4, [&mut x, &mut z]);
    assert_eq!((x[0], z[0]), (0b1010, 0b0110));
    let back = PauliCodec::term_from_planes([&x, &z], 4);
    assert!(back == term);
    assert_eq!(back.weight, 3);
}
