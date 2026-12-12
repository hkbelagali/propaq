# Rust coding guidelines

Instructions for coding agents implementing, modifying, or reviewing Rust code. Use these rules for libraries, applications, and native scientific-computing kernels. Read `DOCUMENTATION_GUIDELINES.md` when changing public interfaces or documentation.

## 1. Scope and precedence

- Inspect `Cargo.toml`, workspace configuration, `rust-toolchain.toml`, `rustfmt.toml`, lint configuration, CI, and adjacent code before editing.
- Respect the crate's Rust edition, minimum supported Rust version (MSRV), target platforms, features, and public compatibility commitments. Do not introduce newer language or library features without checking compatibility.
- Follow the repository's established conventions when they differ from defaults here. Do not reformat unrelated code or undertake an unsolicited architectural rewrite.
- Prefer a focused, correct change over speculative generalization. Use the standard library and existing project dependencies before adding another dependency.
- Treat the language reference as authoritative for semantics, the Rust Style Guide for formatting, and the Rust API Guidelines as recommendations for library design. The additional engineering rules in this file are coding-agent defaults, not official language mandates.

## 2. Formatting and naming

- Let `rustfmt` determine layout. Do not manually align code or fight the configured formatter. Use the configured edition and style edition.
- Use `snake_case` for functions, methods, variables, modules, and fields; `UpperCamelCase` for types, traits, and enum variants; `SCREAMING_SNAKE_CASE` for constants and statics. Follow Rust conventions for lifetime and type parameter names.
- Name functions according to behavior and types according to their role. Use conventional short names for indices and mathematical quantities where the context is clear.
- Accessor names ordinarily omit `get_`: use `len()`, `name()`, or `capacity()`. Preserve established distinctions such as collection `get()` for optional lookup.
- Use `as_*` for inexpensive views or conversions, `to_*` for conversions that may perform work or allocate, and `into_*` for consuming conversions. Follow the exact standard-library convention for the operation in question.
- Use `iter()`, `iter_mut()`, and `into_iter()` for iteration by shared reference, mutable reference, and ownership, respectively.
- Use consistent domain vocabulary. Do not include redundant type names, meaningless prefixes, or names describing implementation when the public contract is more stable.

## 3. Ownership, borrowing, and lifetimes

- Decide whether an operation observes, mutates, or consumes data before choosing its signature. Borrow with `&T`, mutate with `&mut T`, or take `T` when ownership is required.
- Accept borrowed slices and strings (`&[T]`, `&str`) when collection-specific or owned behavior is unnecessary. Use `&Path` for borrowed paths rather than requiring an owned `PathBuf`.
- Return owned values when the output must own its data; return borrowed values when their lifetime naturally follows the input. Do not return a reference to temporary or locally owned data.
- Do not add `clone()`, `to_owned()`, `Arc`, `Rc`, or a mutex merely to make the borrow checker accept a design. First examine the lifetime and data-flow requirements. Cloning is appropriate when independent ownership is genuinely necessary.
- Prefer moving values or borrowing subfields over copying large buffers. Use `mem::take` or `mem::replace` only when the replacement state is semantically valid.
- Use lifetime elision where unambiguous. Introduce explicit lifetimes only when needed to express relationships. Do not impose `'static` bounds to conceal a lifetime-design issue.
- Use `Cow` only when both borrowed and owned cases matter; prefer a straightforward concrete type otherwise.
- Do not assume `Copy` is free for large values. Implement it only for types with appropriate value semantics, taking public API stability into account.

## 4. Types and invariants

- Represent distinct states with enums instead of combinations of booleans or loosely related optional fields. Use newtypes when confusing two values would be a realistic correctness risk.
- Use `Option<T>` for ordinary absence and `Result<T, E>` for fallible operations. Do not use sentinel integers, empty strings, or NaNs as substitutes for explicit state unless the domain contract requires them.
- Keep invariant-bearing fields private; validate in constructors and expose operations that preserve invariants. Avoid public mutable access that can silently invalidate an object.
- Implement standard traits when their contracts are satisfied: `Debug`, `Clone`, `Default`, equality, ordering, hashing, and `Display` as appropriate. Never derive ordering merely to satisfy a constraint when the result lacks meaningful semantics.
- Ensure `Eq` and `Hash` agree. Avoid pretending ordinary floating-point values have total equality or ordering; use deliberate policies such as `total_cmp` where appropriate.
- Use checked conversions (`TryFrom`, checked arithmetic) when truncation, sign changes, or overflow would corrupt the result. Use `as` only when its conversion behavior is intentional and justified.
- Choose `usize` for indexing and allocation sizes, fixed-width types for specified binary formats, and numeric types based on the domain rather than habit.

## 5. Control flow and iteration

- Use `match` for meaningful alternatives; prefer exhaustive matching when changes to an enum should force callers to reconsider their behavior. Use `if let` or `let ... else` for a single interesting pattern.
- Propagate failures with `?` when the caller can handle them. Prefer an early return over deep nesting when it makes the successful path clearer.
- Use iterator adapters for clear transformations, filtering, and reductions. Use ordinary `for` loops for stateful operations, mutation, or complex branching when they communicate intent better.
- Avoid unnecessary `collect()` calls between transformations. Use `collect::<Result<_, _>>()` for fallible iteration when suitable rather than discarding errors.
- Use lazy alternatives (`unwrap_or_else`, `ok_or_else`, `or_else`) when the alternative is expensive or side-effecting; use eager forms for cheap values.
- Avoid indexing when direct iteration, `zip`, `windows`, or `chunks` expresses the algorithm. Check equal lengths explicitly if silent truncation by `zip` is not valid.
- Prefer obvious expressions and tail returns where idiomatic. Do not force one-liners, nested combinators, or macros at the expense of legibility.

Example (borrow data, validate once, and keep the kernel simple):

```rust
fn dot(lhs: &[f64], rhs: &[f64]) -> Option<f64> {
    if lhs.len() != rhs.len() {
        return None;
    }
    Some(lhs.iter().zip(rhs).map(|(x, y)| x * y).sum())
}
```

Here `None` is a small internal interface's mismatch signal; prefer a meaningful `Result` error for a public API where a shape mismatch is invalid input.

## 6. Library API design and interoperability

- Minimize the public surface. Use `pub(crate)` or narrower visibility for internal interfaces. Do not export an item solely to unit-test it.
- Prefer standard library types and trait contracts at public boundaries when they fit. Implement `From` for infallible, semantically natural conversions and `TryFrom` for fallible ones; implement `AsRef`/`AsMut` where a cheap reference conversion is meaningful.
- Provide natural collection interfaces (`IntoIterator`, `FromIterator`, `Extend`) when useful. Respect conventional trait behavior, including operator semantics.
- Prefer concrete types for a single implementation. Use generics and traits for actual polymorphism, not just to anticipate hypothetical backends. Use dynamic dispatch where runtime heterogeneity is required, rather than treating it as inherently bad.
- Use `impl Trait` where opaque types or concise generic parameters improve the interface without removing flexibility callers actually need.
- Introduce builders when many optional parameters or staged construction make them helpful. Use ordinary constructors for simple types.
- Keep getters cheap and predictable; do not hide expensive computations, blocking I/O, or mutation behind accessors. Make allocation and ownership transfer apparent in interfaces.
- Consider auto traits (`Send`, `Sync`, `Unpin`), exposed trait bounds, enum exhaustiveness, and public fields when changing public types; they affect downstream compatibility.
- Do not add Serde or other ecosystem integrations indiscriminately. Add them when the crate needs them, with feature policy consistent with the repository.
- Keep public API contracts stable. Do not silently change accepted input, return values, ordering, error variants, or numerical behavior. Consider `#[non_exhaustive]` when designing deliberately extensible public enums or structs; adding it later can break callers.

### 6.1 Creational patterns

For each new public type or construction workflow, consider the patterns below. Use the appropriate pattern whenever it simplifies construction, enforces valid state, or separates implementation selection from use. Prefer an inherent constructor when it is sufficient. These are engineering choices, not mandatory Rust language constructs.

| Pattern | Purpose and selection | Idiomatic Rust implementation |
| --- | --- | --- |
| Direct constructor | Create one known type with a small set of required inputs. | `Type::new`, `try_new` for fallible construction, and `Default` only for meaningful defaults. |
| Named constructor | Express distinct input forms or construction policies. | `from_parts`, `with_capacity`, `From`, `TryFrom`, or `FromStr` according to the actual contract. |
| Simple factory | Choose or configure a concrete implementation at runtime. | Free function or associated function returning a concrete type, enum, or `Box<dyn Trait>` as needed. |
| Factory method | Let an implementation choose how a product is created through a common interface. | Trait-associated function or method with an associated product type. Use `Self: Sized` where an associated constructor is not dyn-compatible. |
| Abstract factory | Create a compatible family of related products, such as a backend's compiler and executor. | Factory trait with associated types for static dispatch or dyn-compatible methods returning trait objects for runtime dispatch. |
| Builder | Assemble complex inputs, optional settings, or staged construction. | Separate builder type, fluent configuration methods, and a terminal `build`, `try_build`, or domain-specific operation. |
| Prototype | Create an independent value using an existing value as a template. | `Clone` or an explicit copy-with-changes operation. Document shared resources and copy cost. |
| Dependency injection | Supply collaborators rather than hard-coding construction inside a component. | Constructor parameters, generics, closures, or borrowed/owned trait objects. |
| Singleton / lazy initialization | Maintain one shared resource when uniqueness is a real invariant. | Prefer explicit ownership. Use `OnceLock` or `LazyLock` when supported and justified. |

- Follow Rust API Guidelines C-CTOR and C-BUILDER. Put normal constructors in an inherent `impl`. Do not create factory classes or traits that merely forward to `new`.
- Use a closed enum for a small, known set of alternatives. Prefer generics and associated types when the caller knows the implementation at compile time. Use trait objects when heterogeneous or runtime-selected implementations are required. Avoid boxing solely to imitate an object-oriented pattern.
- Give builder constructors required inputs. Keep optional settings explicit, use meaningful defaults, and perform cross-field validation at the terminal operation. Return a domain-specific `Result` when validation can fail. Do not expose a partially valid product.
- For reusable builders, prefer `&mut self -> &mut Self` configuration and a borrowed terminal method when no ownership transfer is needed. For consuming builders, use `self -> Self` configuration and a consuming terminal method. Avoid cloning large buffers just to implement builder reuse.
- Consider typestate builders when construction order or mandatory stages need compile-time enforcement. Prefer a conventional validated builder when typestate would add excessive generic complexity or burden the public interface.
- For factories, make implementation selection explicit, reject unsupported choices with informative errors, and keep the product contract independent of the selection mechanism. Avoid a global registry unless runtime registration is a real requirement.
- Use `Clone` only where its semantics are clear. Cloning an `Arc` shares data rather than making an independent deep copy. Do not use global singletons as a substitute for passing dependencies.
- Test required settings, defaults, invalid combinations, construction failures, each supported factory branch, and repeatability or resource ownership where promised. Review public API compatibility when introducing or replacing a construction pattern.

## 7. Errors, panics, and diagnostics

- Return `Result` for invalid external input, I/O failures, unsupported operations, and other expected failures. Return `Option` for absence that does not need an error diagnosis.
- Use specific, matchable error types for libraries when callers need to recover differently. Implement `std::error::Error` and `Display` as appropriate and retain underlying error sources. Use a project-standard error crate if already adopted.
- Attach context at useful boundaries without obscuring the original error. Avoid mapping unrelated failures to a generic success value or an uninformative string.
- Use `panic!`, `assert!`, `unwrap()`, or `expect()` for genuine invariant failures, intentional documented panicking interfaces, or tests/examples where appropriate. Never use them as a shortcut for normal recoverable failures.
- An `expect()` on an established invariant should communicate why failure is impossible or unexpected. Do not claim an invariant without checking the relevant construction and mutation paths.
- Never use `debug_assert!` as the only check of a condition required for memory safety or correctness in release builds.
- Avoid writing to stdout/stderr inside reusable libraries unless explicitly part of their interface. Return errors and use the project's logging/tracing mechanism for optional diagnostics.
- Do not suppress diagnostics, turn errors into warnings, or catch panics merely to produce a successful result. Document panic behavior when callers can encounter it.

## 8. Modules and architecture

- Organize modules around coherent domain responsibilities. Keep the algorithm independent of I/O, CLI, GUI, or language bindings where feasible.
- Prefer composition and focused functions. Avoid pass-through wrappers, factories, and trait hierarchies that do not add semantics.
- Avoid needless `mod.rs` migrations or splitting every type into its own module. Follow the existing layout and the crate's edition.
- Keep `lib.rs` and binary entry points readable. Put reusable application behavior in library modules if reuse or testability warrants it.
- Use explicit imports and qualified names when they clarify provenance. Avoid broad glob imports except conventional uses such as a prelude or `use super::*` in unit tests.
- Avoid unnecessary public re-exports. Maintain an intentional facade if the project already uses one.

### 8.1 Post-feature architecture review

Follow the mandatory post-feature architecture review in `AGENTS.md`. Reassess constructor and factory boundaries, builder invariants, trait and enum choices, ownership, module responsibilities, static versus dynamic dispatch, and native bindings after a substantial public API addition. Record the rationale for retaining or changing these patterns and verify the final design.

## 9. Performance and numerical kernels

- Establish correctness and a baseline before optimization. Prefer better algorithms, reduced asymptotic cost, and suitable data structures to speculative micro-optimizations.
- Profile representative release builds. Measure allocations, memory traffic, cache locality, and latency/throughput as relevant. Do not infer a speedup from code shape alone.
- Avoid redundant allocation, copying, format conversion, and intermediate collections in hot paths. Reserve capacity when a reliable size estimate is available; do not reserve huge speculative buffers.
- Consider reusable workspaces and in-place operations when they measurably help, but keep aliasing and mutation contracts explicit.
- Choose data layout from access patterns (contiguous buffers, strides, sparse/dense representation, structure-of-arrays versus array-of-structures). Do not assume one layout is always superior.
- Avoid repeated validation in an inner loop when a checked outer boundary establishes the same invariant. Never drop necessary checks without an equivalent guarantee.
- Prefer safe slice operations over raw pointers or unchecked indexing. Inspect optimized code and benchmark before considering unsafe optimization.
- Make arithmetic policies explicit: overflow behavior, floating-point precision, NaN/Inf handling, rounding, accumulation order, and numerical tolerance. Do not use arbitrary epsilons to hide algorithmic errors.
- Check numerical kernels against a simple reference implementation; include difficult inputs, not only random well-conditioned examples. Do not trade accuracy for speed silently.
- Use benchmark tooling already adopted by the project (such as Criterion). Measure comparable workloads, build profiles, thread counts, and accuracy.

## 10. Concurrency and asynchronous code

- Use ownership, scoped threads, message passing, or disjoint mutable references to minimize shared mutable state. Use `Arc` and synchronization when sharing is genuinely necessary.
- Do not hold locks across unrelated work, callbacks, blocking operations, or `.await` points unless the protocol explicitly requires it and the lock type supports it.
- Use atomics only with a justified memory-ordering argument. Do not replace locks with ad hoc lock-free code for presumed speed.
- For CPU-bound data-parallel work, use the repository's established approach (for example Rayon) when granularity and measured workload justify it. Avoid nested pools and oversubscription.
- Do not introduce an async runtime for synchronous work. Separate blocking computation from async executor threads when appropriate.
- Document cancellation, thread-safety, and ordering guarantees where externally observable. Test parallel and serial paths for equivalent results within the stated numerical contract.

## 11. Unsafe code and FFI

- Default to safe Rust. Introduce `unsafe` only for a concrete requirement that safe interfaces cannot meet adequately; obtain approval for new unsafe optimizations when repository policy requires it.
- Keep each unsafe operation as narrow as practical. Place a `// SAFETY:` explanation immediately beside it, identifying the actual invariants that justify the operation.
- Public unsafe interfaces must describe caller obligations in a `# Safety` section. Safe interfaces must enforce their own safety preconditions; callers of safe functions must not be able to trigger undefined behavior.
- Check validity, initialization, alignment, bounds, allocation provenance, lifetime, aliasing, ownership, and concurrency assumptions as applicable. Do not equate passing tests with proof of soundness.
- Preserve correct ABI, layout, unwind behavior, and allocation/deallocation ownership at FFI boundaries. Use `#[repr(C)]` where a C-compatible representation is required, not as a general optimization.
- Test unsafe paths adversarially. Use Miri, sanitizers, or platform tools when applicable; acknowledge what these tools cannot cover.
- For PyO3 bindings, keep Python object handling at a narrow boundary and native algorithms in ordinary Rust. Validate dtype, shape, strides, lifetime, and mutability when borrowing arrays; never assume contiguity or exclusive access without a guarantee.
- Batch boundary crossings; avoid repeated Python object conversions in native hot loops. Detach from the interpreter for suitable long-running Rust-only work using the API supported by the pinned PyO3 version (`Python::detach` in modern versions). Do not access interpreter-bound objects outside the permitted context or assume the GIL guarantees safety on free-threaded Python.
- Map expected Rust errors to suitable Python exceptions. Do not let panics become the routine error-handling protocol for bindings.

## 12. Cargo, dependencies, and compatibility

- Respect workspace membership, package manifests, feature defaults, MSRV, and the repository's lockfile policy.
- Avoid adding dependencies for operations the standard library handles clearly. Evaluate maintenance, license, platform support, transitive cost, and compatibility before adding one.
- Keep features additive where possible. Do not make enabling one feature silently remove existing functionality. Test meaningful combinations, including no-default-feature builds when supported.
- Do not change default features, edition, toolchain, release profile, or dependency versions incidentally. Avoid hiding numerical or performance changes in configuration edits.
- Do not enable unstable features, global compiler flags, or architecture-specific instructions without checking supported toolchains and target CPUs. Use runtime detection or documented target restrictions when needed.

## 13. Testing and verification

- Add focused regression tests for bugs and tests of new observable behavior. Put private unit tests near implementation and integration tests under `tests/` where appropriate.
- Cover normal cases, boundaries, empty and invalid input, failure paths, invariants, and supported feature configurations. Use deterministic inputs or explicitly seeded randomness for reproducibility.
- Check exact results where appropriate and justified absolute/relative tolerances for floating-point results. Include independent small reference cases for scientific algorithms.
- Prefer testing public behavior over internal call sequences. Do not weaken assertions, mark failures ignored, or mock away the code being changed to make tests pass.
- Keep tests isolated from real network services, global configuration, and execution order unless an integration test explicitly requires them.
- Use doctests for public examples. Add explicit assertions to examples that are intended to verify numerical or algorithmic behavior.
- Run the repository's prescribed checks. Typical workspace commands (adjust package, feature and target selection):

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
```

- Use `--all-features` only if simultaneous features are supported; otherwise exercise the documented feature matrix. Run release-mode tests or benchmarks when overflow, performance, or optimization-dependent behavior matters.
- Do not introduce blanket `#[allow(...)]` or disable checks. If a specific lint is inappropriate, use the narrowest justified allowance and explain it.
- Report which commands were actually run, their outcomes, and any skipped or blocked checks. Never claim successful verification without executing it.

## 14. References

Primary Rust project sources:

- [Rust Style Guide](https://doc.rust-lang.org/style-guide/) — formatting and style.
- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/) and [checklist](https://rust-lang.github.io/api-guidelines/checklist.html) — library conventions (recommendations, not language requirements).
- [The Rust Programming Language](https://doc.rust-lang.org/book/) — ownership, types, traits, error handling, testing, concurrency.
- [The Rust Reference](https://doc.rust-lang.org/reference/) — language semantics; [undefined behavior](https://doc.rust-lang.org/reference/behavior-considered-undefined.html).
- [Standard library documentation](https://doc.rust-lang.org/std/) — actual contracts of types, traits, and methods.
- [Cargo Book](https://doc.rust-lang.org/cargo/) — build configuration, dependencies, features, tests.
- [Clippy Book](https://doc.rust-lang.org/clippy/) — lint categories and configuration.
- [Rustonomicon](https://doc.rust-lang.org/nomicon/) — unsafe Rust and FFI guidance; consult the Reference and current API contracts for authoritative semantics.
- [rustdoc Book](https://doc.rust-lang.org/rustdoc/) — Rust documentation and doctests.

- [Rust API Guidelines, constructors (C-CTOR)](https://rust-lang.github.io/api-guidelines/predictability.html#c-ctor).
- [Rust API Guidelines, builders (C-BUILDER)](https://rust-lang.github.io/api-guidelines/type-safety.html#c-builder).
- [Rust Reference, dyn compatibility](https://doc.rust-lang.org/reference/items/traits.html#dyn-compatibility).
- [Standard library, OnceLock](https://doc.rust-lang.org/std/sync/struct.OnceLock.html) and [LazyLock](https://doc.rust-lang.org/std/sync/struct.LazyLock.html).

Optional ecosystem references (official documentation for the named projects, not Rust language standards):

- [PyO3 performance guide](https://pyo3.rs/main/performance.html) — native Python extensions; consult the pinned version's guide.
- [Rayon documentation](https://docs.rs/rayon/) — data parallelism.

The code-organization, performance-measurement, scientific-computing, and agent-verification rules are pragmatic project defaults synthesized from these references and general engineering practice. They are not claimed to be mandatory Rust standards.
