use super::*;

fn shared_model() -> ActionModel {
    let shared = Scalar::parameter(0).cos();
    let readout = Scalar::real(1.5) * shared.clone() * Scalar::parameter(1).sin()
        - Scalar::real(0.5) * shared * Scalar::parameter(2).sin();
    ActionModel {
        program: Scalar::compile(&[readout]),
        n_params: 3,
        n_terms: 2,
    }
}

#[test]
fn shared_tape_matches_independent_trigonometric_evaluation() {
    let model = shared_model();
    let samples = vec![vec![0.3, 0.7, 1.1], vec![-0.8, 0.2, 0.0]];
    let values = model.evaluate_batch(samples.clone()).unwrap();
    for (parameters, value) in samples.iter().zip(values) {
        let expected =
            parameters[0].cos() * (1.5 * parameters[1].sin() - 0.5 * parameters[2].sin());
        assert!((value - expected).abs() < 1e-12);
    }
    assert_eq!(model.n_params(), 3);
    assert_eq!(model.n_terms(), 2);
    assert_eq!(
        model
            .program
            .instructions
            .iter()
            .filter(|op| matches!(op, Instruction::Cos(_)))
            .count(),
        1
    );
}

#[test]
fn evaluation_rejects_missing_nonfinite_and_complex_real_readouts() {
    let model = shared_model();
    assert!(model.evaluate(vec![0.0]).is_err());
    assert!(model.evaluate(vec![0.0, 1.0, f64::NAN]).is_err());
    let complex = ActionModel {
        program: Scalar::compile(&[Scalar::constant(Complex64::new(1.0, 2.0))]),
        n_params: 0,
        n_terms: 1,
    };
    assert!(complex.evaluate(vec![]).is_err());
    assert_eq!(
        complex.evaluate_complex(vec![]).unwrap(),
        Complex64::new(1.0, 2.0)
    );
}

#[test]
fn tape_round_trip_preserves_evaluation_and_metadata() {
    let model = shared_model();
    let path = std::env::temp_dir().join(format!("propaq-shared-tape-{}.gz", std::process::id()));
    let path = path.to_str().unwrap();
    model.save(path).unwrap();
    let loaded = ActionModel::load(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let parameters = vec![0.3, 0.7, 1.1];
    assert_eq!(
        model.evaluate(parameters.clone()).unwrap(),
        loaded.evaluate(parameters).unwrap()
    );
    assert_eq!(model.n_params(), loaded.n_params());
    assert_eq!(model.n_terms(), loaded.n_terms());
    assert_eq!(model.n_nodes(), loaded.n_nodes());
}

#[test]
fn loading_rejects_invalid_roots_and_parameter_slots() {
    let cases = [
        (vec![Instruction::Constant(Complex64::new(1.0, 0.0))], 1),
        (vec![Instruction::Parameter(1)], 0),
        (vec![Instruction::Add(0, 0)], 0),
    ];
    for (case, (instructions, root)) in cases.into_iter().enumerate() {
        let model = ActionModel {
            program: Program {
                instructions,
                roots: vec![root],
            },
            n_params: 1,
            n_terms: 1,
        };
        let path = std::env::temp_dir().join(format!(
            "propaq-invalid-tape-{}-{case}.gz",
            std::process::id()
        ));
        let path = path.to_str().unwrap();
        model.save(path).unwrap();
        let loaded = ActionModel::load(path);
        std::fs::remove_file(path).unwrap();
        assert!(loaded.is_err());
    }
}
