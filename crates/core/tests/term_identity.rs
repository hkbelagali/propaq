use propaq_core::algebra::basis::BasisKind;
use propaq_core::io::terms::{BasisId, INTRINSIC_HASHES};

#[test]
fn native_and_custom_declarations_share_intrinsic_identity() {
    for (hash, kind) in INTRINSIC_HASHES {
        let expected = BasisId::new(kind, 2);
        for declared in [kind, BasisKind::Custom] {
            assert_eq!(
                BasisId::new(declared, 2).with_hash(hash).normalized(),
                expected
            );
        }
    }
}

#[test]
fn incompatible_layouts_and_kinds_retain_their_hashes() {
    for (hash, kind) in INTRINSIC_HASHES {
        let other = match kind {
            BasisKind::Pauli => BasisKind::Majorana,
            _ => BasisKind::Pauli,
        };
        for id in [
            BasisId::new(other, 2).with_hash(hash),
            BasisId::new(kind, 4).with_hash(hash),
            BasisId::new(BasisKind::Custom, 4).with_hash(hash),
            BasisId::new(kind, 2).with_hash("0123456789abcdef"),
        ] {
            assert_eq!(id.normalized(), id);
        }
    }
}
