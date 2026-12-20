use super::*;
use crate::algebra::strings::BasisString;

const W: usize = 1;

struct TestAlgebra;

impl Basis<W> for TestAlgebra {
    const BITS_PER_UNIT: usize = 2;
    const KIND: crate::algebra::basis::BasisKind = crate::algebra::basis::BasisKind::Pauli;

    type GenContext = BasisString<W>;
    type Rotation = Self;

    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        ctx
    }

    fn weight(mono: &BasisString<W>, _n_units: usize) -> u32 {
        mono.count() as u32
    }
    fn trace(mono: &BasisString<W>, _n_units: usize, diag_state: &[u64]) -> f64 {
        let f = diag_state.first().copied().unwrap_or(0);
        if mono.words()[0] & f == 0 {
            1.0
        } else {
            -1.0
        }
    }
}
impl RotationKernel<W> for TestAlgebra {
    type Context = BasisString<W>;

    fn make_signed_gen_context(gen: &BasisString<W>, sign: f64) -> Self::Context {
        assert_eq!(sign, 1.0, "the test algebra carries no generator sign");
        *gen
    }

    fn anticommutes(ctx: &Self::Context, mono: &BasisString<W>) -> bool {
        mono.parity_and(ctx)
    }
    fn fold_generator(ctx: &Self::Context) -> &BasisString<W> {
        ctx
    }

    fn product(ctx: &Self::Context, mono: &BasisString<W>) -> (BasisString<W>, Complex64) {
        (*mono ^ *ctx, Complex64::new(0.0, 1.0))
    }
}

type Op = TermSum<f64, u16, W>;

fn mono(bits: &[usize]) -> BasisString<W> {
    BasisString::from_positions(bits.iter().copied())
}

fn values(op: &Op) -> std::collections::HashMap<u64, f64> {
    op.iter().map(|(k, c)| (k.words()[0], *c)).collect()
}

unsafe extern "C" fn emit_child_action(
    keys: *const u64,
    rows: usize,
    _generator: *const u64,
    _angle: u64,
    _phase_re: f64,
    _phase_im: f64,
    _kind: u32,
    api: *const crate::algebra::compiled::RuntimeApi,
    context: *mut std::ffi::c_void,
) -> i32 {
    // SAFETY: the engine passes `runtime_api()`, which is a `'static` table.
    let api = unsafe { &*api };
    for row in 0..rows {
        // SAFETY: `keys` holds `rows` words because `W` is 1, and `row < rows`.
        let child = unsafe { *keys.add(row) + 1 };
        // SAFETY: `context` is the arena pointer the engine passed to this
        // function, and the table entry has the matching ABI.
        let factor = unsafe { (api.scalar_constant)(context, 1.0, 0.0) };
        // SAFETY: same `context`. `&child` points to one readable key word,
        // which is the key width of this test basis.
        let expansion = unsafe { (api.expansion_single)(context, &child, factor) };
        // SAFETY: same `context`. `row < rows`, the row count of the arena.
        if unsafe { (api.emit_expansion)(context, row, expansion) } != 0 {
            return -1;
        }
    }
    0
}

unsafe extern "C" fn canonical_child(
    keys: *const u64,
    rows: usize,
    _n_units: usize,
    _api: *const crate::algebra::compiled::RuntimeApi,
    _context: *mut std::ffi::c_void,
    output: *mut u64,
) -> i32 {
    for row in 0..rows {
        // SAFETY: `keys` and `output` each hold `rows` words, and `row < rows`.
        // The engine sizes `output` as `rows * word_count` with `W` equal to 1.
        unsafe { *output.add(row) = *keys.add(row) + 1 };
    }
    0
}

unsafe extern "C" fn canonical_failure(
    _keys: *const u64,
    _rows: usize,
    _n_units: usize,
    _api: *const crate::algebra::compiled::RuntimeApi,
    _context: *mut std::ffi::c_void,
    _output: *mut u64,
) -> i32 {
    -1
}

fn runtime_basis(canonical: usize) -> std::sync::Arc<crate::algebra::compiled::CompiledBasis> {
    use crate::algebra::basis::BasisKind;
    use crate::algebra::compiled::{CompiledBasis, CompiledBasisSpec, FLAG_HAS_ACTION};

    let spec = CompiledBasisSpec {
        basis_name: "test".into(),
        file_identity: "test".into(),
        source_hash: [0; 32],
        kind: BasisKind::Custom,
        n_units: 1,
        bits_per_unit: 1,
        state_bits_per_unit: 1,
        word_count: W,
        max_positions_per_weight: None,
        flags: FLAG_HAS_ACTION,
        dynamic_action: Some(emit_child_action as *const () as usize),
        symbolic_action: None,
        fixed_action: None,
        max_fixed_branches: 0,
        weight: None,
        overlap: None,
        canonical: Some(canonical),
        keep: None,
        noise_key: None,
        fold: None,
        rotation_sign: None,
    };
    // SAFETY: the addresses are functions of this file with the declared
    // dynamic action and canonical query ABIs. They are `'static` items, so
    // they stay live. `word_count` is `W`, the key width the callbacks assume.
    Arc::new(unsafe { CompiledBasis::try_new(spec) }.expect("test spec is valid"))
}

fn run_runtime_child(canonical: usize) -> (Op, Vec<Routed<f64, W>>) {
    let mut op = Op::new(1);
    op.add(&mono(&[0]), 1.0).unwrap();
    op.set_runtime_basis(
        Some(runtime_basis(canonical)),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let basis = op.runtime_basis.clone().unwrap();
    let rows = [0];
    let mut outbox = vec![Vec::new()];
    let gate = ActionGate {
        angle: Some(crate::algebra::compiled::RuntimeScalar::Numeric(
            Complex64::new(0.0, 0.0),
        )),
        phase: Complex64::new(1.0, 0.0),
        kind: crate::algebra::compiled::ACTION_ROTATION,
    };
    op.apply_runtime_rows(
        &basis,
        &rows,
        &mono(&[]),
        gate,
        &mut Outbox::new(1, &mut outbox),
    );
    (op, outbox.pop().unwrap())
}

#[test]
fn runtime_action_canonicalizes_emitted_children_before_routing() {
    let (op, routed) = run_runtime_child(canonical_child as *const () as usize);
    assert_eq!(op.coeff(0), &0.0);
    assert_eq!(routed.len(), 1);
    assert_eq!(routed[0].key.words()[0], 0b11);
}

#[test]
fn runtime_canonical_query_failure_leaves_source_coefficients_unchanged() {
    let (op, routed) = run_runtime_child(canonical_failure as *const () as usize);
    assert_eq!(op.coeff(0), &1.0);
    assert!(routed.is_empty());
    assert!(op.batch_failed());
}

#[test]
fn add_folds_a_duplicate_key_instead_of_appending() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    op.add(&mono(&[1]), 2.0).unwrap();
    op.add(&mono(&[0]), 3.0).unwrap();
    assert_eq!(op.len(), 2, "the duplicate must fold, not append");
    let v = values(&op);
    assert_eq!(v[&0b01], 4.0);
    assert_eq!(v[&0b10], 2.0);
}

#[test]
fn a_commuting_term_is_untouched_by_a_rotation() {
    let mut op = Op::new(8);
    op.add(&mono(&[1]), 5.0).unwrap();
    // Overlap with generator {0} is zero, so it commutes.
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[0]), &0.7, &EmitCutoff::none())
        .unwrap();
    assert_eq!(added, 0);
    assert_eq!(op.len(), 1);
    assert_eq!(*op.coeff(0), 5.0);
}

#[test]
fn an_anticommuting_term_splits_into_cos_and_sin_branches() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 2.0).unwrap();
    let angle = 0.3f64;
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[0]), &angle, &EmitCutoff::none())
        .unwrap();
    assert_eq!(added, 1);
    assert_eq!(op.len(), 2);
    let v = values(&op);
    assert!((v[&0b01] - 2.0 * angle.cos()).abs() < 1e-12, "cos branch");
    assert!(
        (v[&0b00] - -(2.0 * angle.sin())).abs() < 1e-12,
        "sin branch"
    );
}

fn paired_generator() -> BasisString<W> {
    mono(&[0, 1])
}

#[test]
fn a_child_landing_on_an_existing_row_accumulates_rather_than_appending() {
    let mut op = Op::new(8);
    // Both keys anticommute with {0,1}, and each maps onto the other.
    op.add(&mono(&[0]), 2.0).unwrap();
    op.add(&mono(&[1]), 3.0).unwrap();
    assert_eq!(op.len(), 2);
    let added = op
        .apply_rotation::<TestAlgebra>(&paired_generator(), &0.3, &EmitCutoff::none())
        .unwrap();
    assert_eq!(
        added, 0,
        "both children already exist, so nothing is appended"
    );
    assert_eq!(op.len(), 2);
}

#[test]
fn the_sine_branch_is_taken_against_the_pre_rotation_coefficient() {
    let angle = 0.4f64;
    let (c0, c1) = (2.0f64, 5.0f64);
    let mut op = Op::new(8);
    op.add(&mono(&[0]), c0).unwrap();
    op.add(&mono(&[1]), c1).unwrap();
    op.apply_rotation::<TestAlgebra>(&paired_generator(), &angle, &EmitCutoff::none())
        .unwrap();

    let v = values(&op);
    let (sin_t, cos_t) = angle.sin_cos();
    let want_0 = c0 * cos_t - c1 * sin_t;
    let want_1 = c1 * cos_t - c0 * sin_t;
    assert!(
        (v[&0b01] - want_0).abs() < 1e-12,
        "got {}, want {want_0}",
        v[&0b01]
    );
    assert!(
        (v[&0b10] - want_1).abs() < 1e-12,
        "got {}, want {want_1}",
        v[&0b10]
    );
}

#[test]
fn a_phase_only_rotation_scales_without_appending() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 2.0).unwrap();
    op.add(&mono(&[1]), 3.0).unwrap();
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[0]), &std::f64::consts::PI, &EmitCutoff::none())
        .unwrap();
    assert_eq!(added, 0);
    assert_eq!(op.len(), 2, "a phase-only rotation must not grow the store");
    let v = values(&op);
    assert!(
        (v[&0b01] + 2.0).abs() < 1e-12,
        "anticommuting term scaled by cos(pi)"
    );
    assert_eq!(v[&0b10], 3.0, "commuting term untouched");
}

#[test]
fn a_weight_cutoff_suppresses_the_child_at_emit_time() {
    let mut op = Op::new(8);
    op.add(&mono(&[0, 1]), 1.0).unwrap();
    let cutoff = EmitCutoff {
        max_weight: Some(2),
        ..Default::default()
    };
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[2]), &0.3, &cutoff)
        .unwrap();
    assert_eq!(added, 0, "the over-weight child must never be created");
    assert_eq!(op.len(), 1);
}

#[test]
fn a_coefficient_cutoff_suppresses_a_small_child_at_emit_time() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1e-12).unwrap();
    let cutoff = EmitCutoff {
        min_coeff: Some(1e-6),
        ..Default::default()
    };
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[0]), &0.3, &cutoff)
        .unwrap();
    assert_eq!(added, 0, "the tiny child must never be created");
    assert_eq!(op.len(), 1);
}

#[test]
fn a_pair_rescue_keeps_the_branch_its_partner_paid_for() {
    let angle = 0.3f64;
    let (big, small) = (1.0f64, 1e-9f64);
    let cutoff = EmitCutoff {
        min_coeff: Some(1e-6),
        ..Default::default()
    };
    let mut op = Op::new(8);
    op.add(&mono(&[0]), big).unwrap();
    op.add(&mono(&[1]), small).unwrap();
    op.apply_rotation::<TestAlgebra>(&paired_generator(), &angle, &cutoff)
        .unwrap();

    let v = values(&op);
    let (sin_t, cos_t) = angle.sin_cos();
    assert_eq!(op.len(), 2, "a rescue must not create a row");
    assert!(
        (v[&0b01] - (big * cos_t - small * sin_t)).abs() < 1e-18,
        "the rejected branch is owed back to its partner, got {}",
        v[&0b01]
    );
    assert!(
        (v[&0b10] - (small * cos_t - big * sin_t)).abs() < 1e-15,
        "the cleared branch"
    );
}

#[test]
fn a_term_floor_suppresses_the_lossy_predicates_while_the_store_is_small() {
    let angle = 0.3f64;
    let biting = EmitCutoff {
        min_coeff: Some(1e-6),
        ..Default::default()
    };
    assert!(
        biting.at_size(1).min_coeff.is_some(),
        "no floor set, so nothing is suppressed"
    );

    let floored = EmitCutoff {
        min_coeff: Some(1e-6),
        min_terms: Some(1000),
        ..Default::default()
    };
    assert!(
        floored.at_size(10).min_coeff.is_none(),
        "below the floor the bound must be off"
    );
    assert!(
        floored.at_size(1000).min_coeff.is_some(),
        "at the floor the bound comes back"
    );

    let tiny = 1e-9f64;
    let gen = mono(&[0]);
    let mut with_floor = Op::new(8);
    with_floor.add(&mono(&[0]), tiny).unwrap();
    let effective = floored.at_size(with_floor.len());
    with_floor
        .apply_rotation::<TestAlgebra>(&gen, &angle, &effective)
        .unwrap();
    assert_eq!(
        with_floor.len(),
        2,
        "below the floor the tiny branch must survive"
    );

    let mut no_floor = Op::new(8);
    no_floor.add(&mono(&[0]), tiny).unwrap();
    let effective = biting.at_size(no_floor.len());
    no_floor
        .apply_rotation::<TestAlgebra>(&gen, &angle, &effective)
        .unwrap();
    assert_eq!(
        no_floor.len(),
        1,
        "without a floor the same branch must be refused"
    );
}

#[test]
fn a_term_floor_carries_through_a_lossless_copy() {
    let c = EmitCutoff {
        max_weight: Some(3),
        min_coeff: Some(1e-6),
        min_terms: Some(50),
        ..Default::default()
    };
    let l = c.lossless();
    assert_eq!(l.min_terms, Some(50));
    assert!(l.max_weight.is_none() && l.min_coeff.is_none() && l.term.is_none());
}

#[test]
fn a_pair_rescue_does_not_revive_a_branch_neither_half_earned() {
    let angle = 0.3f64;
    let cutoff = EmitCutoff {
        min_coeff: Some(1e-6),
        ..Default::default()
    };
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1e-9).unwrap();
    op.add(&mono(&[1]), 2e-9).unwrap();
    op.apply_rotation::<TestAlgebra>(&paired_generator(), &angle, &cutoff)
        .unwrap();

    let v = values(&op);
    let cos_t = angle.cos();
    assert_eq!(op.len(), 2);
    assert!((v[&0b01] - 1e-9 * cos_t).abs() < 1e-24);
    assert!((v[&0b10] - 2e-9 * cos_t).abs() < 1e-24);
}

#[test]
fn a_pair_rescue_needs_both_halves_in_the_store() {
    let cutoff = EmitCutoff {
        min_coeff: Some(1e-6),
        ..Default::default()
    };
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1e-9).unwrap();
    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[0]), &0.3, &cutoff)
        .unwrap();
    assert_eq!(added, 0, "a lone tiny term still may not create a child");
    assert_eq!(op.len(), 1);
}

#[test]
fn repeated_rotations_keep_the_store_deduplicated() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    for _ in 0..12 {
        op.apply_rotation::<TestAlgebra>(&mono(&[0]), &0.3, &EmitCutoff::none())
            .unwrap();
    }

    assert_eq!(op.len(), 2, "dedup on insert must bound the orbit");
}

#[test]
fn expectation_sums_coefficient_times_trace() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 2.0).unwrap();
    op.add(&mono(&[1]), 3.0).unwrap();
    let got = op.expectation::<TestAlgebra>(&[0b01]);
    assert!((got - (-2.0 + 3.0)).abs() < 1e-12);
}

#[test]
fn rows_are_never_removed_so_indices_stay_stable() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    let key0 = op.key(0);
    for _ in 0..8 {
        op.apply_rotation::<TestAlgebra>(&mono(&[1]), &0.3, &EmitCutoff::none())
            .unwrap();
    }
    assert_eq!(op.key(0), key0, "row 0 must still hold its original key");
}

#[test]
fn u16_positions_are_wide_enough_for_this_width() {
    assert!(BasisString::<W>::num_bits() <= u16::MAX as usize);
}

struct QubitLocalNoise {
    unit: usize,
    factor: f64,
}

impl crate::policy::term_kernel::NoiseKernel for QubitLocalNoise {
    fn depends(&self) -> crate::policy::term_kernel::Depends {
        crate::policy::term_kernel::Depends::KEY
    }

    fn factor(&self, term: crate::policy::term_kernel::TermView<'_>) -> crate::error::Result<f64> {
        let touched = term.words[self.unit / 64] >> (self.unit % 64) & 1 != 0;
        Ok(if touched { self.factor } else { 1.0 })
    }
}

struct WeightOnlyNoise {
    damping: f64,
}

impl crate::policy::term_kernel::NoiseKernel for WeightOnlyNoise {
    fn factor(&self, term: crate::policy::term_kernel::TermView<'_>) -> crate::error::Result<f64> {
        Ok((-self.damping * term.weight as f64).exp())
    }
}

struct SupportOnly {
    allowed: u64,
}

impl crate::policy::term_kernel::TruncationKernel for SupportOnly {
    fn depends(&self) -> crate::policy::term_kernel::Depends {
        crate::policy::term_kernel::Depends::KEY
    }

    fn keep(
        &self,
        term: crate::policy::term_kernel::TermView<'_>,
        _coeff_magnitude: f64,
    ) -> crate::error::Result<bool> {
        Ok(term.words[0] & !self.allowed == 0)
    }
}

#[test]
fn scale_by_key_damps_only_the_terms_touching_the_chosen_unit() {
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    op.add(&mono(&[1]), 1.0).unwrap();
    op.add(&mono(&[0, 1]), 1.0).unwrap();
    op.scale_by_key::<TestAlgebra>(
        &QubitLocalNoise {
            unit: 0,
            factor: 0.25,
        },
        crate::policy::term_kernel::LayerContext::default(),
    )
    .unwrap();
    let v = values(&op);
    assert_eq!(v[&0b01], 0.25);

    assert_eq!(v[&0b10], 1.0);
    assert_eq!(v[&0b11], 0.25);
}

#[test]
fn a_weight_only_kernel_matches_the_table_pass_bit_for_bit() {
    let damping = 0.37;
    let keys = [mono(&[0]), mono(&[1]), mono(&[0, 1]), mono(&[2, 3, 4])];
    let mut by_table = Op::new(8);
    let mut by_kernel = Op::new(8);
    for (i, key) in keys.iter().enumerate() {
        by_table.add(key, 1.0 + i as f64).unwrap();
        by_kernel.add(key, 1.0 + i as f64).unwrap();
    }
    by_table.scale_by_weight::<TestAlgebra>(|w| (-damping * w as f64).exp());
    by_kernel
        .scale_by_key::<TestAlgebra>(
            &WeightOnlyNoise { damping },
            crate::policy::term_kernel::LayerContext::default(),
        )
        .unwrap();
    assert_eq!(values(&by_table), values(&by_kernel));
}

#[test]
fn scale_by_key_spans_more_than_one_batch_chunk() {
    let n = crate::policy::term_kernel::KERNEL_BATCH + 37;
    let mut op = Op::new(32);
    for i in 0..n {
        op.add(&BasisString::<W>::from_words([i as u64 + 1]), 1.0)
            .unwrap();
    }
    op.scale_by_key::<TestAlgebra>(
        &QubitLocalNoise {
            unit: 0,
            factor: 0.5,
        },
        crate::policy::term_kernel::LayerContext::default(),
    )
    .unwrap();
    for i in 0..n {
        let expected = if (i as u64 + 1) & 1 != 0 { 0.5 } else { 1.0 };
        assert_eq!(*op.coeff(i), expected, "row {i} scaled wrongly");
    }
}

#[test]
fn a_failed_noise_batch_leaves_its_coefficients_unscaled() {
    struct FailingFactor;

    impl crate::policy::term_kernel::NoiseKernel for FailingFactor {
        fn factor(
            &self,
            term: crate::policy::term_kernel::TermView<'_>,
        ) -> crate::error::Result<f64> {
            if term.weight == 1 {
                return Ok(0.5);
            }
            Err(crate::error::Error::Runtime("factor unavailable".into()))
        }
    }

    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    op.add(&mono(&[0, 1]), 2.0).unwrap();
    let before = values(&op);
    let error = op
        .scale_by_key::<TestAlgebra>(&FailingFactor, Default::default())
        .unwrap_err();
    assert_eq!(error.to_string(), "factor unavailable");
    assert_eq!(values(&op), before);
}

#[test]
fn a_failed_child_predicate_returns_a_propagation_error() {
    struct FailingPredicate;

    impl crate::policy::term_kernel::TruncationKernel for FailingPredicate {
        fn keep(
            &self,
            _: crate::policy::term_kernel::TermView<'_>,
            _: f64,
        ) -> crate::error::Result<bool> {
            Err(crate::error::Error::Runtime("predicate unavailable".into()))
        }
    }

    let cutoff = EmitCutoff {
        term: Some(std::sync::Arc::new(FailingPredicate)),
        ..Default::default()
    };
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();
    let error = op
        .apply_rotation::<TestAlgebra>(&paired_generator(), &0.3, &cutoff)
        .unwrap_err();
    assert!(matches!(error, PropagationError::Policy(_)));
    assert_eq!(error.to_string(), "predicate unavailable");
}

#[test]
fn a_term_predicate_refuses_a_child_outside_its_support_mask() {
    let cutoff = EmitCutoff {
        term: Some(std::sync::Arc::new(SupportOnly { allowed: 0b0011 })),
        ..Default::default()
    };
    let mut op = Op::new(8);
    op.add(&mono(&[0]), 1.0).unwrap();

    let added = op
        .apply_rotation::<TestAlgebra>(&mono(&[2]), &0.3, &cutoff)
        .unwrap();
    assert_eq!(added, 0, "a child outside the mask must not be created");
    assert_eq!(op.len(), 1);

    let added = op
        .apply_rotation::<TestAlgebra>(&paired_generator(), &0.3, &cutoff)
        .unwrap();
    assert_eq!(added, 1);
}

#[test]
fn reclaim_by_kernel_agrees_with_the_per_term_predicate() {
    let kernel = SupportOnly { allowed: 0b0101 };
    let mut op = Op::new(8);
    for key in [mono(&[0]), mono(&[1]), mono(&[2]), mono(&[0, 2])] {
        op.add(&key, 1.0).unwrap();
    }
    let dropped = op
        .reclaim_by_kernel::<TestAlgebra>(
            &kernel,
            crate::policy::term_kernel::LayerContext::default(),
        )
        .unwrap();
    assert_eq!(dropped, 1, "only {{1}} leaves the mask");
    let v = values(&op);
    assert_eq!(v.len(), 3);
    assert!(!v.contains_key(&0b10));
}
