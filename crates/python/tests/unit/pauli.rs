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
