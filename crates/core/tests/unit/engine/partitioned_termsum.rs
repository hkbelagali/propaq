use super::*;
use crate::engine::partition::EmitCutoff;
use num_complex::Complex64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const W: usize = 1;

#[test]
fn initial_frame_allows_one_bit_basis_unit_counts() {
    let operator = PartitionedTermSum::<f64, u8, 1>::new(64, 1);
    assert!(operator.is_empty());
    assert_eq!(operator.frame.len(), 64);
    let operator = PartitionedTermSum::<f64, u8, 1>::with_inline_positions(64, 1, 4);
    assert!(operator.is_empty());
    assert_eq!(operator.frame.len(), 64);
}

#[test]
fn bulk_initialization_preserves_duplicate_addition_order() {
    let inputs: Vec<_> = (0..8)
        .flat_map(|_| {
            (0..256u64).flat_map(|key| {
                [1e16, 1.0, -1e16, 2.0]
                    .into_iter()
                    .map(move |coefficient| (BasisString::from_words([key]), coefficient))
            })
        })
        .collect();
    for (workers, partitions) in [(1, 1), (4, 4), (4, 8)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut serial = Part::new(8, partitions);
        let mut bulk = Part::new(8, partitions);
        for (key, coefficient) in &inputs {
            serial.add(key, *coefficient).unwrap();
        }
        pool.install(|| bulk.add_many(inputs.iter().copied()))
            .unwrap();
        let collect = |part: &Part| values(part.iter::<TestAlgebra>().map(|(k, s, c)| (k, s * c)));
        assert_eq!(collect(&bulk), collect(&serial));
    }
}

/// The same minimal algebra the single-partition tests use.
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

struct BatchAlgebra;

impl Basis<W> for BatchAlgebra {
    const BITS_PER_UNIT: usize = 2;
    const KIND: crate::algebra::basis::BasisKind = crate::algebra::basis::BasisKind::Pauli;
    const HAS_ACTION: bool = true;
    const HAS_NOISE_ACTION: bool = true;
    type GenContext = BasisString<W>;
    type Rotation = TestAlgebra;

    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        ctx
    }
    fn weight(mono: &BasisString<W>, n_units: usize) -> u32 {
        TestAlgebra::weight(mono, n_units)
    }
    fn trace(mono: &BasisString<W>, n_units: usize, state: &[u64]) -> f64 {
        TestAlgebra::trace(mono, n_units, state)
    }
    fn action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        panic!("the test action must use its batch kernel")
    }
    fn noise_action(
        _ctx: &Self::GenContext,
        term: &BasisString<W>,
        mut emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        emit(*term, Complex64::new(0.5, 0.0));
    }
}

static BATCH_CALLS: AtomicUsize = AtomicUsize::new(0);
static BATCH_TEST_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" fn fake_batch(
    keys: *const u64,
    rows: usize,
    generator: *const u64,
    _angle: f64,
    out_keys: *mut u64,
    out_factors: *mut f64,
    out_counts: *mut u32,
) -> i32 {
    BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    for row in 0..rows {
        // SAFETY: `BatchKernel::call` checked the buffers. `keys` holds `rows`
        // words, `generator` holds one word, and `row < rows`. `batch_cutoff`
        // sets `max_branches` to 2, so `out_keys` holds `rows * 2` words and
        // `out_factors` holds `rows * 4` values. Every index below stays
        // inside those lengths. `out_counts` holds `rows` entries.
        unsafe {
            let key = *keys.add(row);
            let gen = *generator;
            let base = row * 2;
            *out_keys.add(base) = key;
            *out_keys.add(base + 1) = key ^ gen;
            *out_factors.add(base * 2) = 0.5;
            *out_factors.add(base * 2 + 1) = 0.0;
            *out_factors.add((base + 1) * 2) = 0.25;
            *out_factors.add((base + 1) * 2 + 1) = 0.0;
            *out_counts.add(row) = 2;
        }
    }
    0
}

unsafe extern "C" fn failed_batch(
    _keys: *const u64,
    _rows: usize,
    _generator: *const u64,
    _angle: f64,
    _out_keys: *mut u64,
    _out_factors: *mut f64,
    _out_counts: *mut u32,
) -> i32 {
    BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    7
}

unsafe extern "C" fn overflowing_batch(
    _keys: *const u64,
    rows: usize,
    _generator: *const u64,
    _angle: f64,
    _out_keys: *mut u64,
    _out_factors: *mut f64,
    out_counts: *mut u32,
) -> i32 {
    BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `BatchKernel::call` checked that `out_counts` holds `rows`
    // entries, and `row < rows`.
    unsafe {
        for row in 0..rows {
            *out_counts.add(row) = 3;
        }
    }
    0
}

fn batch_cutoff(address: usize, words: usize, n_units: usize, batch_size: usize) -> EmitCutoff {
    // SAFETY: each caller passes the address of one of the `extern "C"`
    // functions above. They are `'static` items with the batch kernel ABI.
    // `words`, `n_units` and the branch count 2 match what those functions
    // write.
    let kernel = unsafe {
        crate::engine::partition::BatchKernel::try_new(address, words, n_units, 2, batch_size)
    }
    .expect("test kernel metadata is valid");
    EmitCutoff {
        batch_kernel: Some(Arc::new(kernel)),
        ..EmitCutoff::default()
    }
}

type Part = PartitionedTermSum<f64, u16, W>;
type Single = TermSum<f64, u16, W>;

fn mono(bits: &[usize]) -> BasisString<W> {
    BasisString::from_positions(bits.iter().copied())
}

fn values<I: Iterator<Item = (BasisString<W>, f64)>>(it: I) -> std::collections::HashMap<u64, f64> {
    it.filter(|(_, c)| *c != 0.0)
        .map(|(k, c)| (k.words()[0], c))
        .collect()
}

#[test]
fn batch_action_routes_children_and_retains_identity_across_chunks() {
    let _guard = BATCH_TEST_LOCK.lock().unwrap();
    let mut op = Part::new(8, 1);
    op.add(&mono(&[0]), 2.0).unwrap();
    op.add(&mono(&[2]), 4.0).unwrap();
    BATCH_CALLS.store(0, Ordering::Relaxed);
    let cutoff = batch_cutoff(fake_batch as *const () as usize, W, 8, 1);

    op.apply_rotation::<BatchAlgebra>(&mono(&[5]), &0.3, &cutoff)
        .unwrap();

    let got = values(
        op.iter::<BatchAlgebra>()
            .map(|(key, sign, coeff)| (key, sign * coeff)),
    );
    assert_eq!(BATCH_CALLS.load(Ordering::Relaxed), 2);
    assert_eq!(got.len(), 4);
    assert_eq!(got[&mono(&[0]).words()[0]], 1.0);
    assert_eq!(got[&mono(&[2]).words()[0]], 2.0);
    assert_eq!(got[&mono(&[0, 5]).words()[0]], 0.5);
    assert_eq!(got[&mono(&[2, 5]).words()[0]], 1.0);
}

#[test]
fn batch_status_and_branch_overflow_fail_before_consuming_that_chunk() {
    let _guard = BATCH_TEST_LOCK.lock().unwrap();
    for address in [
        failed_batch as *const () as usize,
        overflowing_batch as *const () as usize,
    ] {
        let mut op = Part::new(8, 1);
        op.add(&mono(&[0]), 2.0).unwrap();
        op.add(&mono(&[2]), 4.0).unwrap();
        BATCH_CALLS.store(0, Ordering::Relaxed);
        let cutoff = batch_cutoff(address, W, 8, 1);
        assert!(matches!(
            op.apply_rotation::<BatchAlgebra>(&mono(&[5]), &0.3, &cutoff),
            Err(crate::engine::partition::PropagationError::BatchKernelFailure)
        ));
        assert_eq!(BATCH_CALLS.load(Ordering::Relaxed), 1);
        let got = values(
            op.iter::<BatchAlgebra>()
                .map(|(key, sign, coeff)| (key, sign * coeff)),
        );
        assert_eq!(got, std::collections::HashMap::from([(1, 2.0), (4, 4.0)]));
    }
}

#[test]
fn batch_metadata_mismatch_is_rejected_before_calling_the_pointer() {
    let _guard = BATCH_TEST_LOCK.lock().unwrap();
    for (words, n_units) in [(2, 8), (W, 9)] {
        let mut op = Part::new(8, 1);
        op.add(&mono(&[0]), 2.0).unwrap();
        BATCH_CALLS.store(0, Ordering::Relaxed);
        let cutoff = batch_cutoff(fake_batch as *const () as usize, words, n_units, 1);
        assert!(matches!(
            op.apply_rotation::<BatchAlgebra>(&mono(&[5]), &0.3, &cutoff),
            Err(crate::engine::partition::PropagationError::BatchKernelFailure)
        ));
        assert_eq!(BATCH_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(
            values(
                op.iter::<BatchAlgebra>()
                    .map(|(key, sign, coeff)| (key, sign * coeff)),
            ),
            std::collections::HashMap::from([(1, 2.0)])
        );
    }
}

#[test]
fn lossless_cutoff_preserves_the_batch_kernel() {
    let cutoff = batch_cutoff(fake_batch as *const () as usize, W, 8, 1);
    let lossless = cutoff.lossless();
    assert!(Arc::ptr_eq(
        cutoff.batch_kernel.as_ref().unwrap(),
        lossless.batch_kernel.as_ref().unwrap()
    ));
}

#[test]
fn basis_noise_does_not_call_the_gate_batch_kernel() {
    let _guard = BATCH_TEST_LOCK.lock().unwrap();
    let mut op = Part::new(8, 1);
    op.add(&mono(&[0]), 2.0).unwrap();
    BATCH_CALLS.store(0, Ordering::Relaxed);
    let cutoff = batch_cutoff(fake_batch as *const () as usize, W, 8, 1);

    op.apply_noise_action::<BatchAlgebra>(0.2, &cutoff).unwrap();

    assert_eq!(BATCH_CALLS.load(Ordering::Relaxed), 0);
    assert_eq!(
        values(
            op.iter::<BatchAlgebra>()
                .map(|(key, sign, coeff)| (key, sign * coeff)),
        ),
        std::collections::HashMap::from([(1, 1.0)])
    );
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn run_both(
    seed: u64,
    n_partitions: usize,
    n_gates: usize,
) -> (
    std::collections::HashMap<u64, f64>,
    std::collections::HashMap<u64, f64>,
) {
    run_both_with(seed, n_partitions, n_gates, &EmitCutoff::none())
}

fn run_both_with(
    seed: u64,
    n_partitions: usize,
    n_gates: usize,
    cutoff: &EmitCutoff,
) -> (
    std::collections::HashMap<u64, f64>,
    std::collections::HashMap<u64, f64>,
) {
    run_both_inner(seed, n_partitions, n_gates, cutoff)
}

fn run_both_inner(
    seed: u64,
    n_partitions: usize,
    n_gates: usize,
    cutoff: &EmitCutoff,
) -> (
    std::collections::HashMap<u64, f64>,
    std::collections::HashMap<u64, f64>,
) {
    let mut rng = Rng(seed);
    let seeds: Vec<(BasisString<W>, f64)> = (0..4)
        .map(|_| (mono(&[rng.below(6) as usize]), 1.0 + rng.unit()))
        .collect();
    let gates: Vec<(BasisString<W>, f64)> = (0..n_gates)
        .map(|_| {
            let a = rng.below(6) as usize;
            let b = (a + 1 + rng.below(5) as usize) % 6;
            (mono(&[a, b]), 0.1 + rng.unit())
        })
        .collect();

    let mut single = Single::new(8);
    for (k, c) in &seeds {
        single.add(k, *c).unwrap();
    }
    for (g, angle) in &gates {
        single
            .apply_rotation::<TestAlgebra>(g, angle, cutoff)
            .unwrap();
    }

    let mut part = Part::new(8, n_partitions);
    for (k, c) in &seeds {
        part.add(k, *c).unwrap();
    }
    for (g, angle) in &gates {
        part.apply_rotation::<TestAlgebra>(g, angle, cutoff)
            .unwrap();
    }

    (
        values(single.iter().map(|(k, c)| (k, *c))),
        values(
            part.iter::<TestAlgebra>()
                .map(|(k, sign, c)| (k, sign * *c)),
        ),
    )
}

#[test]
fn one_partition_matches_the_single_partition_engine() {
    let (want, got) = run_both(0x9E37_79B9_7F4A_7C15, 1, 20);
    assert_eq!(got, want);
}

#[test]
fn the_pair_rescue_is_independent_of_partition_count() {
    let cutoff = EmitCutoff {
        min_coeff: Some(0.1),
        ..Default::default()
    };
    for &s in &[1usize, 2, 3, 5, 8] {
        let (want, got) = run_both_with(0x1234_5678_9ABC_DEF1, s, 40, &cutoff);
        assert_eq!(got.len(), want.len(), "{s} partitions: term count diverged");
        for (key, wv) in &want {
            let gv = got
                .get(key)
                .unwrap_or_else(|| panic!("{s} partitions: key {key} missing"));
            assert!(
                (gv - wv).abs() <= 1e-9 * wv.abs().max(1.0),
                "{s} partitions: key {key} diverged: got {gv} want {wv}"
            );
        }
    }
}

#[test]
fn reclaim_drops_decayed_terms_and_leaves_the_store_usable() {
    let cutoff = EmitCutoff {
        min_coeff: Some(0.1),
        ..Default::default()
    };
    let mut op = PartitionedTermSum::<f64, u8, W>::new(8, 4);
    for k in 0..24u64 {
        op.add(&mono(&[(k % 6) as usize, ((k / 6) + 1) as usize]), 1.0)
            .unwrap();
    }
    let before = op.len();
    assert!(
        before > 4,
        "need enough terms to spread over four partitions"
    );

    op.scale_by_weight::<TestAlgebra>(|_| 1e-6);
    let dropped = op.reclaim::<TestAlgebra>(&cutoff).unwrap();
    assert_eq!(dropped, before, "every term was below the cutoff");
    assert_eq!(op.len(), 0);

    op.add(&mono(&[0]), 1.0).unwrap();
    op.apply_rotation::<TestAlgebra>(&mono(&[0]), &0.3, &EmitCutoff::none())
        .unwrap();
    assert_eq!(op.len(), 2, "the rebuilt store must still branch");
}

#[test]
fn reclaim_keeps_what_the_cutoff_still_admits() {
    let cutoff = EmitCutoff {
        min_coeff: Some(0.1),
        ..Default::default()
    };
    let mut op = PartitionedTermSum::<f64, u8, W>::new(8, 4);
    op.add(&mono(&[0]), 1.0).unwrap();
    op.add(&mono(&[1]), 1e-9).unwrap();
    op.add(&mono(&[2]), 0.5).unwrap();
    let dropped = op.reclaim::<TestAlgebra>(&cutoff).unwrap();
    assert_eq!(dropped, 1, "only the term under the cutoff goes");
    assert_eq!(op.len(), 2);
}

#[test]
fn reclaim_without_a_cutoff_is_a_no_op() {
    let mut op = PartitionedTermSum::<f64, u8, W>::new(8, 4);
    op.add(&mono(&[0]), 1e-30).unwrap();
    assert_eq!(op.reclaim::<TestAlgebra>(&EmitCutoff::none()).unwrap(), 0);
    assert_eq!(
        op.len(),
        1,
        "nothing may be dropped when nothing was asked for"
    );
}

#[test]
fn partition_count_does_not_change_the_result() {
    for &s in &[1usize, 2, 3, 4, 8, 16] {
        let (want, got) = run_both(0x2545_F491_4F6C_DD1D, s, 24);
        assert_eq!(got.len(), want.len(), "{s} partitions: term count diverged");
        for (key, wv) in &want {
            let gv = got
                .get(key)
                .unwrap_or_else(|| panic!("{s} partitions: key {key} missing"));
            assert!(
                (gv - wv).abs() <= 1e-9 * wv.abs().max(1.0),
                "{s} partitions: key {key} diverged: got {gv} want {wv}"
            );
        }
    }
}

#[test]
fn a_term_lives_only_in_the_partition_that_owns_its_key() {
    let mut part = Part::new(8, 4);
    let mut rng = Rng(0x853C_49E6_748F_EA9B);
    for _ in 0..64 {
        part.add(&mono(&[rng.below(6) as usize]), 1.0).unwrap();
    }
    for _ in 0..12 {
        let a = rng.below(6) as usize;
        let b = (a + 1) % 6;
        part.apply_rotation::<TestAlgebra>(&mono(&[a, b]), &0.3, &EmitCutoff::none())
            .unwrap();
    }
    for (idx, p) in part.partitions.iter().enumerate() {
        for (key, _) in p.iter() {
            assert_eq!(
                partition_of(&key, 4),
                idx,
                "a key was stored outside its owning partition"
            );
        }
    }
}

#[test]
fn expectation_agrees_across_partition_counts() {
    let diag_state = [0b101u64];
    let mut baseline = None;
    for &s in &[1usize, 2, 5, 8] {
        let mut part = Part::new(8, s);
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        for _ in 0..16 {
            part.add(&mono(&[rng.below(6) as usize]), 1.0 + rng.unit())
                .unwrap();
        }
        for _ in 0..10 {
            let a = rng.below(6) as usize;
            let b = (a + 1) % 6;
            part.apply_rotation::<TestAlgebra>(&mono(&[a, b]), &0.3, &EmitCutoff::none())
                .unwrap();
        }
        let got = part.expectation::<TestAlgebra>(&diag_state);
        match baseline {
            None => baseline = Some(got),
            Some(want) => assert!(
                (got - want).abs() < 1e-9,
                "{s} partitions: expectation {got} vs {want}"
            ),
        }
    }
}

#[test]
fn a_phase_only_rotation_scales_every_partition_without_appending() {
    let mut part = Part::new(8, 4);
    for q in 0..6usize {
        part.add(&mono(&[q]), 1.0).unwrap();
    }
    let before = part.len();
    let added = part
        .apply_rotation::<TestAlgebra>(&mono(&[0, 1]), &std::f64::consts::PI, &EmitCutoff::none())
        .unwrap();
    assert_eq!(added, 0);
    assert_eq!(
        part.len(),
        before,
        "a phase-only rotation must not grow the store"
    );
}

#[test]
fn an_empty_operator_is_a_no_op() {
    let mut part = Part::new(8, 4);
    assert_eq!(
        part.apply_rotation::<TestAlgebra>(&mono(&[0]), &0.3, &EmitCutoff::none())
            .unwrap(),
        0
    );
    assert!(part.is_empty());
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
        Ok(if term.words[self.unit / 64] >> (self.unit % 64) & 1 != 0 {
            self.factor
        } else {
            1.0
        })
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

    fn keep_batch(
        &self,
        batch: &crate::policy::term_kernel::BatchView<'_>,
        _coeff_magnitudes: &[f64],
        out: &mut [u8],
    ) -> crate::error::Result<()> {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u8::from(batch.term(i).words[0] & !self.allowed == 0);
        }
        Ok(())
    }
}

#[test]
fn scale_by_key_gives_the_same_answer_at_every_partition_count() {
    let keys: Vec<_> = (0..24usize).map(|q| mono(&[q % 6, (q + 2) % 6])).collect();
    let mut baseline = None;
    for s in [1usize, 2, 4, 8] {
        let mut part = Part::new(8, s);
        for (i, key) in keys.iter().enumerate() {
            part.add(key, 1.0 + i as f64).unwrap();
        }
        part.scale_by_key::<TestAlgebra>(
            &QubitLocalNoise {
                unit: 3,
                factor: 0.125,
            },
            crate::policy::term_kernel::LayerContext::default(),
        )
        .unwrap();
        let got = values(part.iter::<TestAlgebra>().map(|(k, sign, c)| (k, sign * c)));
        match baseline {
            None => baseline = Some(got),
            Some(ref want) => assert_eq!(&got, want, "{s} partitions disagreed"),
        }
    }
}

#[test]
fn scale_by_key_matches_the_single_partition_operator() {
    let keys: Vec<_> = (0..10usize).map(|q| mono(&[q % 5])).collect();
    let mut single = Single::new(8);
    let mut part = Part::new(8, 4);
    for (i, key) in keys.iter().enumerate() {
        single.add(key, 1.0 + i as f64).unwrap();
        part.add(key, 1.0 + i as f64).unwrap();
    }
    let kernel = QubitLocalNoise {
        unit: 0,
        factor: 0.25,
    };
    single
        .scale_by_key::<TestAlgebra>(&kernel, crate::policy::term_kernel::LayerContext::default())
        .unwrap();
    part.scale_by_key::<TestAlgebra>(&kernel, crate::policy::term_kernel::LayerContext::default())
        .unwrap();
    assert_eq!(
        values(part.iter::<TestAlgebra>().map(|(k, sign, c)| (k, sign * c))),
        values(single.iter().map(|(k, c)| (k, *c))),
    );
}

#[test]
fn a_term_predicate_reclaims_the_terms_outside_its_mask() {
    let cutoff = EmitCutoff {
        term: Some(std::sync::Arc::new(SupportOnly {
            allowed: 0b0101_0101,
        })),
        ..Default::default()
    };
    let mut part = Part::new(8, 4);
    for q in 0..8usize {
        part.add(&mono(&[q]), 1.0).unwrap();
    }
    let dropped = part.reclaim::<TestAlgebra>(&cutoff).unwrap();
    assert_eq!(dropped, 4, "the four odd positions leave the mask");
    let kept = values(part.iter::<TestAlgebra>().map(|(k, sign, c)| (k, sign * c)));
    assert!(kept.keys().all(|k| k & !0b0101_0101u64 == 0));
}

#[test]
fn a_term_predicate_holds_across_a_whole_rotation_at_every_partition_count() {
    let cutoff = EmitCutoff {
        term: Some(std::sync::Arc::new(SupportOnly {
            allowed: 0b0011_1111,
        })),
        ..Default::default()
    };
    let mut baseline = None;
    for s in [1usize, 2, 4] {
        let mut part = Part::new(8, s);
        for q in 0..6usize {
            part.add(&mono(&[q]), 1.0 + q as f64).unwrap();
        }
        for a in 0..5usize {
            part.apply_rotation::<TestAlgebra>(&mono(&[a, a + 1]), &0.3, &cutoff)
                .unwrap();
        }
        // Nothing outside the mask may have been created along the way.
        let got = values(part.iter::<TestAlgebra>().map(|(k, sign, c)| (k, sign * c)));
        assert!(got.keys().all(|k| k & !0b0011_1111u64 == 0));
        match baseline {
            None => baseline = Some(got),
            Some(ref want) => assert_eq!(&got, want, "{s} partitions disagreed"),
        }
    }
}

#[test]
fn batch_kernel_call_rejects_short_buffers_before_calling() {
    let _guard = BATCH_TEST_LOCK.lock().unwrap();
    BATCH_CALLS.store(0, Ordering::Relaxed);
    // SAFETY: `fake_batch` is a `'static` function with the batch kernel ABI.
    // It writes two branches per row, which matches `max_branches` of 2 and
    // one word per key.
    let kernel = unsafe {
        crate::engine::partition::BatchKernel::try_new(fake_batch as *const () as usize, W, 8, 2, 4)
    }
    .expect("test kernel metadata is valid");
    let keys = [1u64, 2];
    let generator = [4u64];
    let mut factors = [0.0f64; 8];
    let mut counts = [0u32; 2];

    let mut short_keys = [0u64; 3];
    assert!(kernel
        .call(
            &keys,
            &generator,
            0.1,
            &mut short_keys,
            &mut factors,
            &mut counts
        )
        .is_err());
    assert!(kernel
        .call(&keys, &[], 0.1, &mut [0u64; 4], &mut factors, &mut counts)
        .is_err());
    assert_eq!(BATCH_CALLS.load(Ordering::Relaxed), 0);

    let mut out_keys = [0u64; 4];
    let status = kernel
        .call(
            &keys,
            &generator,
            0.1,
            &mut out_keys,
            &mut factors,
            &mut counts,
        )
        .unwrap();
    assert_eq!(status, 0);
    assert_eq!(counts, [2, 2]);
    assert_eq!(out_keys, [1, 5, 2, 6]);
}
