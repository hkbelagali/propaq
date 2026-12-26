use super::*;
use crate::codec::BasisCodec;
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
fn codec_words_round_trip() {
    let term = pauli(0b1010, 0b0110, 4);
    let words = PauliCodec::to_words(&term);
    // From the last qubit to the first. The high bit is z and the low bit is x.
    assert_eq!(words, [0b01_10_11_00]);
    let back = PauliCodec::from_words(&words, 4);
    assert!(back == term);
    assert_eq!((back.weight, PauliCodec::weight(&back)), (3, 3));
}
