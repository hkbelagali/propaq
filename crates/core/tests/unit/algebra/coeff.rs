use super::{CoeffRepr, Complex64};

#[test]
fn numerical_storage_preserves_the_gate_angle() {
    for angle in [0.0, -0.7, std::f64::consts::PI] {
        assert_eq!(<f32 as CoeffRepr>::real_angle(&angle), Some(angle));
        assert_eq!(<f64 as CoeffRepr>::real_angle(&angle), Some(angle));
        assert_eq!(<Complex64 as CoeffRepr>::real_angle(&angle), Some(angle));
    }
}

#[test]
fn nonzero_matches_magnitude_for_subnormals_infinities_and_nan() {
    let values = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for re in values {
        for im in values {
            let value = Complex64::new(re, im);
            assert_eq!(CoeffRepr::is_nonzero(&value), value.norm() > 0.0);
        }
    }
}
