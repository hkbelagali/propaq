# Compiled policy architecture and validation

Independent Python policy definitions now compile through xDSL and LLVM.
`CompiledNoise.factor` returns a real coefficient factor.
`CompiledTruncator.keep` returns a boolean admission decision.
Both are nominal abstract interfaces. Their shared marker bases live in
`propaq._policy_base` to prevent compiler and public-package import cycles.

## Construction and compilation

A policy definition uses ordinary instance fields for scalar parameters,
full-width masks, homogeneous numeric tables and explicit counters.
`model.compile(basis, n_units)` creates an owned binding with fresh state.
The public propagator also accepts definitions directly. Its backend binds
once for each model and observable geometry, then retains that binding.
Use an explicit binding to share state across different propagators.

The frontend extends the existing structured AST visitor and typed xDSL
operations. Numeric and mask lowering reuse the existing LLVM emitters.
There is no second expression interpreter or Python callback in the compiled
kernel path. Verification rejects unsupported source before execution.

Policy helpers are traced transitively. Dependencies are inferred from reads
of keys, circuit layers, coefficient magnitudes and state operations.
Supported arithmetic includes real exponentials and powers, full-width masks,
unsigned wrapping arithmetic and logical shifts. `splitmix64` supplies a
seeded hash with checked unsigned conversion to floating point.

Code caching includes canonical IR, the parameter schema, basis geometry,
compiler version, target triple and CPU features. Bound parameter values are
separate from code. A changed table length or layout creates a different
specialization. Source IR inspection returns a clone.

## Ownership and errors

The private descriptor binds scalar and generated batch entry points to the
same verified policy body. Rust validates addresses, role, geometry,
dependencies and buffer counts against the retained compiler-code owner.
The bound handle owns its immutable parameter buffers and atomic counters.
It retains the executable code for every outstanding worker call.

The core policy traits return errors. Table and word indices are checked.
Arithmetic and nonfinite-factor failures abort the policy call.
Failures propagate through table preparation, noise scaling, emission and
reclaim. Failed batches do not silently enter a different evaluation path.

`PolicyTerm.key` covers the logical basis width. `PolicyTerm.words` exposes
logical little-endian words. Storage padding is not part of its word count.
Bindings validate geometry before execution. Passing a policy bound to a
different basis or size raises an error.

## Evaluation scope and state

Pure weight-only noise uses a table when the basis has a proven weight bound.
Layer-dependent rules can build a table at each layer.
Key-dependent or unbounded rules run through the term kernel.
Explicit `evaluation_scope = "term"` requests term evaluation.

`PolicyCounter.next_u64()` is an explicit effect. Its unsigned value advances
atomically and wraps at 64 bits. Conditional and repeated increments remain
inside the policy body. Batch rows use row order. Parallel workers can
interleave counter operations, so call-dependent state has no promised term
ordering. `reset_state()` restores the initial values.

Automatic evaluation does not tabulate stateful programs. An explicit
`evaluation_scope = "weight_table"` permits state during table construction.
Without a layer dependency, one run consumes the ascending weight domain
once. Shared bindings retain the resulting counter values across runs.

Seeded key thinning is deterministic for a seed and logical key.
It drops coefficients without inverse-probability reweighting and is biased.
It does not promise independent draws when a key is encountered again.

## Engine contracts retained

Noise acts before each Heisenberg layer. Compiled basis actions remain
available for channels that produce several terms, including identity terms.
Basis noise keys and keyed factor tables remain supported.

Truncation retains initial filtering, emit admission, merging and reclaim.
Built-in restrictions compose with the custom predicate at the existing
admission points. The resolved pipeline retains one custom-predicate slot.
`TermBudget` still suppresses lossy policies below the live-term floor.
Binary rotations retain their existing source cosine and small-contribution
behavior. No global coefficient sweep was added.

Term-aware policies see physical keys. The existing Clifford-frame rules
remain in place. Supported real-factor noise works with general surrogates.
Custom magnitude predicates require numerical coefficients and are rejected
for symbolic propagation.

## Verification record

The replacement includes independent formula, cache, layout, state, error,
ownership and descriptor checks. Numerical coverage includes Pauli, Majorana,
Dirac and Weyl. The replacement scripts and batch notebook contain executable
numerical assertions. The notebook reference checker covers the published
examples. Generated extension stubs come from the Rust generator.

The full Python suite passed 1400 tests, with 32 skipped and 42 warnings.
The final release extension passed 83 focused policy tests.
The Rust workspace and documentation tests passed 300 tests.
Mypy passed on 92 source files. Scoped Ruff and formatting checks passed.
Strict workspace Clippy and Rustdoc checks passed.
Both policy scripts and the batch notebook executed successfully.
All 12 published notebooks passed the API reference checker.
Local Markdown links were checked after notebook staging.
MkDocs is not installed in the existing environments, so a rendered site
build was not run. These checks do not constitute formal STE certification.

The controlled benchmark in `benchmarks.engine_rates.compiled_policies`
compares identical retained keys and analytical factors. It separates setup
from repeated public propagation times. Its normalized rate counts noise
input visits, not emitted updates. Measurements include Python term conversion.
See the accompanying benchmark results for the actual hardware and samples.
AMR job `22798934` completed with exit code zero. The median propagation times
were 2.222 seconds for the built-in case and 2.205 to 2.209 seconds for the
compiled paths. Their observed sample ranges overlap.

The design retains existing Rust engine traits and the shared compiler.
The added abstract interfaces describe independent policy families.
The compile-and-bind factory separates executable specialization from
parameter and state ownership. No compatibility loader or alternate compiler
stack remains. The active scientific trajectory keeps its frozen source
and executable and is unaffected by this change.
