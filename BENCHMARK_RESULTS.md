# propaq tracer (3cb39d0d): performance bottlenecks found during the Dec 2026 benchmark reruns

This note lists the bottlenecks found while rerunning the paper's Trotter benchmarks and the Dirac propagation scale test on the tracer branch.
All line numbers refer to commit `3cb39d0d` ("dump refactor for benchmarking on ICER").
On ICER, an unmodified export of that commit is at `/mnt/gs21/scratch/belagal1/trotter_rerun/src`.

Each item gives:

- what we measured (the evidence),
- where the cause is in the source,
- what can be done about it.

Items marked **(inferred)** are explanations that agree with the measurements and the code, but are not confirmed with a profiler.

Hardware: AMD EPYC 7H12 (ICER amd20) unless noted. Dirac runs used AMD EPYC 7763 (data-machine `acm-048`). All runs used 64 threads unless noted.

---

## Summary (largest first)

| # | Bottleneck | Effect seen | Main location |
|---|---|---|---|
| 1 | Compiled bases always use the general "action" path, so the cutoff is applied after a full emit + merge, and every live term is re-checked after every gate | Generic `Propagator(basis=Pauli)` is 3x to 28x slower than native with a coefficient cutoff, and it keeps fewer terms | `partition.rs` (`scan_action_into`, `reclaim_action`), `distributed.rs` (`apply_prepared`), generated module registration |
| 2 | No row selection for bases whose "unchanged" test is not a parity form (Dirac) | Every gate visits every live term. Even with closed-form actions, throughput is memory-bound and falls with the term count | `compiler/passes/analysis.py::unchanged_fold`, `codegen/rust.py::emit_rust`, `InvertedIndex` / `LinearFold::z2` |
| 3 | `Dirac.conjugate` uses generic expansion products (u† · eta · u) for every term | 0.13 to 0.38 x 10^6 terms/s; about 156x slower than a closed form | `propaq/bases/dirac.py::conjugate`, `Dirac.product` |
| 4 | The action path does not detect Clifford / phase-only gates | pi-angle gates create about 1e-16 "junk" children; untruncated term counts grow (642 vs 153) | `distributed.rs::apply_phased_rotation` |
| 5 | Memory per term for Dirac (72 modes) is about 216 B | 1 TB holds about 4.6e9 terms, not the 1e10 strings in the paper | storage width + complex128 coefficients **(inferred)** |
| 6 | The per-gate log is written only after a run completes | An OOM-killed run loses all per-gate data | `run.rs` `gate_records`, `crates/python/src/propagation.rs::write_gate_log` |
| 7 | JIT compile cost and cache key | 1.5 to 16 min per basis per CPU type; the cache never hits across node types | `propaq/compiler/build.py` |

The kernel itself is **not** the bottleneck for Pauli. On identical, untruncated work, generic and native Pauli are within 3 to 8% (item 1, evidence).

---

## 1. Compiled bases use the action path; truncation is applied after merge, over all terms

### Evidence

Ising 6x6 Trotter, coefficient cutoff 1e-6, 64 threads (jobs 22140908 native and 22144774 generic):

| step | generic (s) | native (s) | ratio | final terms generic / native |
|---|---|---|---|---|
| 13 (Pauli) | 1.411 | 0.200 | 7.1 | 1,253,554 / 1,356,753 |
| 15 (Pauli) | 3.638 | 0.344 | 10.6 | 3,663,556 / 4,110,288 |
| 17 (Pauli) | 11.163 | 1.026 | 10.9 | 10,404,285 / 11,801,675 |
| 24 (Pauli) | 613.54 | 31.66 | 19.4 | 149,945,326 / 181,756,727 |
| 22 (Majorana, JW) | 573.90 | 20.31 | 28.3 | — |

The generic path keeps fewer terms and has a larger truncation error.
Ising 3x3, step 10: the untruncated reference is 0.9827939883.
Native (43,909 terms) has an error of 6.5e-6. Generic (43,203 terms) has an error of 1.3e-5.
Without truncation, both paths give bit-identical results (65,792 terms).

Same work, no truncation (job 22143402, Ising 6x6 step 4, 5.185e9 peak terms, identical results):

| threads | native (s) | generic (s) | generic / native |
|---|---|---|---|
| 8 | 742.6 | 762.5 | 1.03 |
| 16 | 374.9 | 387.7 | 1.03 |
| 32 | 206.2 | 216.4 | 1.05 |
| 64 | 108.3 | 116.5 | 1.08 |

Thus the slowdown comes from how truncation is done, not from the compiled kernel.

### Where

1. **Generated module registration.** The JIT module registers `algebra: Compiled`, and `Compiled` declares `type Rotation = NoRotation<ActionContext<W>>`.
   - In the generated Pauli `lib.rs`: line 131 (the `type Rotation`) and lines 297-305 (`define_raw_basis_module! { algebra: Compiled, ... }`).
   - The generator also emits a two-branch `rotation_specialization::Rotation` (line 195, `pub use` at line 297), but the default module does not use it.
   - The registration macro is `crates/python/src/raw_basis.rs:523` (`define_raw_basis_module!`), and `:645` branches on `HAS_ACTION`.
2. **`crates/core/src/algebra/basis.rs:57`:** `HAS_ACTION = !Self::Rotation::ENABLED`. `NoRotation` sets `ENABLED = false` (`:220-222`), so every compiled basis has `HAS_ACTION = true`.
3. **`crates/core/src/engine/distributed.rs`:**
   - `scan_phase` (about `:397-420`) calls `scan_action_into` when `HAS_ACTION`. That function takes **no cutoff**.
   - `apply_prepared` (about `:335-395`) then calls `reclaim_action(cutoff)` on every partition (`:393`).
4. **`crates/core/src/engine/partition.rs`:**
   - `scan_action_into` (`:661`) emits every branch.
   - `reclaim_action` (`:1021`) drops **every live term** with |c| < cutoff (`admits_initial`, `:161`), after every gate.
   - The native two-branch path is different:
     - `scan_into` (`:595`) and `emit_from_row` (`:862-915`) check the sine branch at emission (`EmitPrecheck`, `:181-210`; `admits_child`, `:136`).
     - They hold back a declined branch (`hold_back`, `:844`) and keep it only if its child key already exists (`claim`, `:855`; `drain_claims`, `:768`).
     - Existing terms are never pruned by magnitude.

### Why it is slow (inferred)

- Each gate does an O(N) pass over all live terms in `reclaim_action`, in addition to the scan.
- All sub-cutoff branches are emitted, routed and merged before they are dropped.

The two paths also have different truncation semantics: post-merge pruning of all terms versus emission-time hold-back. So equal cutoffs do not give equal work or equal error.

### What to do

- When `analyze_rotation` succeeds (two-branch, real, XOR rotation), register the existing `rotation_specialization::Rotation` as the module's algebra, so that compiled Pauli/Majorana use `scan_into`.
- In the action path, apply the cutoff at emission, and reclaim only rows that the gate touched, not all rows.
- Decide which truncation semantics is the reference, and document it. The two current semantics give different errors at the same cutoff.

---

## 2. No row selection unless "unchanged" is a parity form (affects Dirac)

### Evidence

- The old `Dirac` basis took 23.6 s for one 6x6 Trotter step at 32 threads; the engine visited nearly every live term at every gate.
- With closed-form actions (`DiracFast`, item 3), each gate still visits every term. Throughput then falls with the term count (job 22150865):

| live terms per gate | terms/s (64 threads) |
|---|---|
| 1e4 to 1e6 | 6.5e7 to 7.0e7 |
| 3e6 to 1e7 | 1.09e8 (peak) |
| 3e7 to 6e7 | 6.3e7 |
| 1.3e8 to 1.6e8 | 4.8e7 |

Hopping and n n gates cost the same (5.2e7 and 5.5e7 terms/s above 1e7 terms). Thus most of the time goes into the per-gate pass over all terms, not into the gate rules **(inferred: memory-bound scan)**.

### Where

- **`propaq/compiler/passes/analysis.py:412` `unchanged_fold`:** it proves a skip predicate only if `conjugate` starts with `if <predicate>: return self`, and the predicate must be a parity form (`% 2` or `& 1`), linear in the term.
- **`propaq/compiler/codegen/rust.py`:** `emit_rust` (`:282`) calls `unchanged_fold` (`:286`). If the result is `None`, it emits `fold = None` (`:336`) and no `selected_action`.
  - The generated Dirac module has `let fold = None;` (line 287).
  - The generated Pauli module builds a fold (line 138).
- **`partition.rs::scan_action_into` (`:661-698`):** without a fold, it calls `A::action` on **every row** (`for i in 0..self.store.len()`).
- `LinearFold::z2` and `InvertedIndex::eval_fold` compute only parities of masked columns. They cannot express "the string has an operator on modes p or q", which is an any-bit test.

### What to do

- Add a support (OR-of-columns) selection mode to `InvertedIndex`: select rows where any bit of a gate mask is set.
- Let the analysis recognise `if (self.bits & mask).none(): return self`, or let a basis declare its gate support directly.

For local Dirac gates this skips most terms per gate, which should matter more as N grows **(inferred)**.

---

## 3. `Dirac.conjugate` uses generic products for every term

### Evidence

Old `Dirac` (job 22149873, and dev-node tests):

- 0.2 to 0.3e6 terms/s on 64 cores; step 3 took 440 s.
- One 6x6 step on the dev node: 50.9 s at 4 threads, 19.6 s at 16 and 17.2 s at 32.
  - Wall time per term-gate was 7.7, 3.0 and 2.6 us.
  - Scaling stopped above 16 threads.

`DiracFast` (closed form, same results):

- One step at 32 threads took 0.151 s against 23.6 s (156x).
- Step 3 of the 1 TB run took 1.78 s against 440 s.

### Where

- `propaq/bases/dirac.py`:
  - `conjugate` always builds u = I + a G + b G^2 and returns `u.adjoint().product(self).product(u)`. That is 3 x 3 expansion terms, so many full-length products per term.
  - `product` loops over all units and over the contraction subsets.

### What was done (outside propaq)

`/mnt/gs21/scratch/belagal1/trotter_rerun/dirac/dirac_fast.py` defines `DiracFast(Dirac)`:

- **Untouched strings.** Strings with no operator on the gate's two modes return `self`. This is exact, because hopping and n n are even operators.
- **Touched strings.** These use 16-entry closed-form tables per gate type: hopping f+_p f_q, hopping f_p f+_q, and n_p n_q.
  - The tables were derived from exact 2-mode Jordan-Wigner matrices, with U = exp(-i angle G / 2).
  - A reorder sign sigma^(par(b) + par(b')) is applied, where sigma is the parity of single operators strictly between p and q.
- **Fallback.** Other generators use a copy of `Dirac.conjugate`.
- **Validation.** 3,000 random cases match `Dirac` to 3.3e-16; the 2x3 ED check agrees to 7e-15.

### What to do

Move the closed-form rules into `propaq/bases/dirac.py`, or generate local two-mode actions in the compiler.

---

## 4. Action path does not detect Clifford / phase-only gates

### Evidence

Hubbard 3x3 step 1, no truncation:

- Expectation values agree (-0.961470222638971).
- Generic keeps 642 terms; native keeps 153.

The difference comes from the pi-angle state-preparation gates. With them, sin(pi) = 1.2e-16 creates junk children. With a cutoff, these children are removed again.

Smaller related effect: the action path also removes exact-zero terms (`reclaim_action`, lossless branch). Native keeps them (491,109 vs 491,421 terms at Hubbard no-prep step 2). Values are identical.

### Where

`crates/core/src/engine/distributed.rs::apply_phased_rotation` (about `:273-321`):

- Clifford deferral requires `self.defer_cliffords && A::SUPPORTS_FRAME && !A::HAS_ACTION`.
- The phase-only shortcut (`C::phase_only_scale`) is filtered by `!A::HAS_ACTION`.

### What to do

Detect pi multiples (and phase-only angles) before the action scan, also when `HAS_ACTION` is true. Or snap |sin| < eps to zero in the compiled action.

---

## 5. Memory per term (Dirac, 72 modes)

### Evidence

In job 22150865, RSS divided by live terms falls as the fixed baseline matters less: about 308 B per term at 3e7 terms, and about 216 B per term at 1.6e8 terms (peak RSS 31.6 GB).

The paper implies about 100 B per string (1e10 strings in about 1 TB). At 216 B per term, 1 TB holds about 4.6e9 terms.

### Where (inferred, not measured)

- **Key width.** 144 key bits need 3 words. `raw_basis.rs:35` (`at_width!`) rounds to the next power of two, so the key uses 4 words (32 B).
- **Coefficients.** Custom bases default to complex128 (16 B; `docs/guides/custom-basis.md`).
- **Other per-term overhead.** Hash index, inverted index columns, and the outbox/claims buffers.

### What to do

1. Measure the per-component sizes.
2. Allow non-power-of-two widths (W = 3).
3. Check whether the inverted index is needed when a basis has no fold (Dirac never uses it).

---

## 6. Per-gate log is written only after the run

### Where

- `crates/core/src/engine/run.rs` collects `gate_records: Vec<GateRecord>` (`:268`, pushed at about `:370`).
- `crates/python/src/propagation.rs:88` `write_gate_log` replays them to a `BufWriter` (`:98-104`) only after the run returns.

### Effect

A run that is killed (OOM or time limit) loses every per-gate record. Long runs also show no live progress. Job 22146334 ran 1.5 h on a 1 TB node with no visible progress.

### What was done (outside propaq)

`/mnt/gs21/scratch/belagal1/trotter_rerun/src_live/crates/core/src/engine/run.rs` is a patched copy. If `PROPAQ_LIVE_GATE_LOG` is set, it appends and flushes one JSON line per gate. It is used through `PROPAQ_SOURCE_DIR`, and it affects only JIT-compiled bases.

### What to do

Stream gate records (with periodic flush) when a `Logger` is set.

---

## 7. JIT compile cost and cache key

### Evidence

| basis | compile time | where |
|---|---|---|
| Pauli | 183.5 s | dev node |
| Pauli | 213.8 s | amd20 |
| Majorana | 77.6 s | dev node |
| Majorana | 95.4 s | amd20 |
| Dirac | 224.6 s and 245.6 s | acm |
| DiracFast | 495 s and 938 s | dev node |
| DiracFast | 778 s | acm |

### Where (`propaq/compiler/build.py`)

- `build_settings` (about `:117-133`) puts the `/proc/cpuinfo` model name and flags into the cache key. A cache built on one node type never hits on another, so every new node type recompiles.
- `cargo_command` (about `:140-146`) uses `cargo build --release -j 1` under a 1500 MiB guard (`guard.py`).
- The generated crate uses `codegen-units = 4` and no LTO (about `:197`). The wheel uses fat LTO; an earlier measurement found at most about 3% gain for traced bases.
- Large closed-form `conjugate` bodies compile much more slowly (DiracFast).

### What to do

- Key the cache on the target features that matter: `target-cpu`, or a resolved feature list.
- Allow more cargo jobs when memory permits.

---

## Compiler frontend limits met while writing DiracFast

These are not performance problems, but they cost time:

- A subclass cannot call a parent method explicitly. `Dirac.conjugate(self, ...)` gives `unknown value 'Dirac'` (`propaq/compiler/frontend.py:226`).
- A helper method's return kind is inferred from its first `return`. A later expansion return then fails with "expected Kind.TERM, got Kind.EXPANSION" (`frontend.py:109`, `_coerce`).
- `1.0 * self` appears to be simplified back to a term, so it does not fix the inferred kind.

---

## Benchmark-suite issues (not propaq performance)

- `bench/experiments/hubbard_trotter/run_propaq_native.py` imported `propaq.circuits.majorana.rotation`, which the refactor renamed to `rotations.py`.
  - It now imports from `propaq.circuits` (uncommitted).
  - The original is saved as `run_propaq_native_pre_tracer_backup.py.txt`.
- The same script uses `MIN_ABS_COEFF = 1e-8`, but the paper's propaq/MonoProp Hubbard data used 1e-6.
  - At 1e-6, the tracer reproduces the archived term counts exactly.
  - Native Hubbard 1e-6 times are 1.07 to 1.11x the archived v0.1.8 times (step 25: 725.8 s vs 653.96 s; single runs on different amd20 nodes).
- `bench/.gitignore:29` ignores everything under `experiments/`. The new `run_propaq_generic.py` runners are therefore not seen by git.

---

## Files used for these measurements (ICER, `/mnt/gs21/scratch/belagal1/trotter_rerun/`)

- `site/`: wheel built from `src/` (unmodified 3cb39d0d), with `RUSTFLAGS=-C target-cpu=znver2`.
- `src_live/`: `src/` plus the live gate log patch (item 6).
- `bench_nocut.py`: the same-work native vs generic benchmark (item 1).
- `dirac/dirac_fast.py`, `dirac/dirac_hubbard_scale.py`, `dirac/dirac_status.py`: the Dirac scale test (items 2, 3, 5).
- Logs:
  - `slurm-*.out`
  - `nocut_22143402.jsonl`
  - `dirac/gates_live_<job>.jsonl`
  - `dirac/rss_<job>.log`
