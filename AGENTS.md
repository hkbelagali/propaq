# Agent instructions

## 1. Mandatory guidelines

Before planning, implementing, modifying, or reviewing code, read the relevant guideline files in full. They are maintained separately to avoid duplicating language-specific and documentation rules in this file.

| Scope | Required reading |
| --- | --- |
| Rust implementation, tests, build configuration, or API design | [`guidelines/RUST_GUIDELINES.md`](guidelines/RUST_GUIDELINES.md) |
| Python implementation, tests, packaging, or API design | [`guidelines/PYTHON_GUIDELINES.md`](guidelines/PYTHON_GUIDELINES.md) |
| Documentation, comments, docstrings, examples, or public API changes | [`guidelines/DOCUMENTATION_GUIDELINES.md`](guidelines/DOCUMENTATION_GUIDELINES.md) |

- Read both language guides for changes spanning Python and Rust, including PyO3 bindings and native extensions.
- Read the documentation guide alongside the relevant language guide when changing documented behavior, public interfaces, comments, or examples.
- If the files are stored alongside this `AGENTS.md` rather than in `guidelines/`, use those copies instead. If a required guide cannot be located, report that limitation; do not invent its contents.
- Apply any more specific `AGENTS.md` instructions governing the files being changed. Follow explicit task requirements and repository configuration over generic guideline defaults. Surface material conflicts rather than silently ignoring them.

## 2. Understand the repository before editing

- Inspect the relevant implementation, callers, tests, and existing abstractions before proposing changes.
- Identify applicable build configuration, supported language versions, dependencies, formatter and linter settings, and CI checks. For Rust, inspect `Cargo.toml` and workspace configuration; for Python, inspect `pyproject.toml` and the configured environment.
- Check the working tree before editing. Preserve existing user changes and unrelated work. Do not revert, overwrite, or reformat unrelated files.
- Use the repository's existing tooling and conventions. Do not introduce parallel implementations or new infrastructure when an appropriate mechanism already exists.
- For nontrivial work, identify the intended behavior, affected interfaces, implementation approach, and validation strategy. Resolve ordinary implementation details independently; ask only when a material requirement cannot be determined safely.

## 3. Engineering principles

- Prefer the simplest correct, idiomatic implementation. Add abstractions when they express a real concept, enforce an invariant, or remove meaningful duplication.
- Explicitly evaluate creational patterns for new public types and construction workflows. Use an appropriate constructor, factory, abstract factory, builder, prototype, or dependency-injection approach whenever it improves the design. Do not add a pattern merely to satisfy a checklist. Follow the language-specific pattern selection guidance.
- In Python, actively identify meaningful nominal interfaces and extensible class families. Use `abc.ABC` and `@abstractmethod` for required subclass contracts, shared lifecycle rules, and interchangeable project-owned implementations. Use protocols or callables instead when structural typing or a function is the better fit.
- Keep changes focused on the requested task. Avoid speculative features, unsolicited refactors, unnecessary wrappers, compatibility shims, dependencies, and configuration options.
- Preserve public API contracts, compatibility commitments, and existing behavior unless a change is explicitly required. Identify intentional breaking changes.
- Use descriptive names, appropriate data structures, explicit invariants, and clear ownership and mutation semantics. Prefer existing standard-library and project facilities.
- Do not conceal defects with broad exception handling, silent fallbacks, unchecked conversions, unnecessary cloning, warning suppressions, or weakened assertions. Handle expected failures at the appropriate boundary.
- Do not leave placeholders, fabricated implementations, or unimplemented branches while claiming a task is complete. Report remaining limitations explicitly.
- Never embed credentials, secrets, machine-specific absolute paths, or sensitive data in source code, tests, examples, or logs.

## 4. Post-feature architecture review

After implementing a substantial public API feature, and before final verification, reassess the design of the codebase in light of the new feature. A substantial feature includes a new public type, backend, extension point, construction workflow, or a material change to existing interface responsibilities.

- Inspect the affected API, its callers, related modules, and existing design patterns as a whole. Trace construction, ownership or state, dependency direction, dispatch, validation, and error propagation across boundaries.
- Identify the creational, structural, and behavioral patterns in use. Check whether each still solves the problem it was introduced for, whether the new feature exposes duplicated policies, and whether a simpler or more appropriate pattern now exists.
- Compare plausible alternatives against correctness, API ergonomics, extensibility, compatibility, testability, coupling, and measured or expected performance. Prefer the simplest design that meets current requirements.
- Apply focused improvements necessary for the new feature when they are within scope. Preserve public contracts unless a breaking change is authorized. Do not use the review as permission for a broad rewrite. Report valuable out-of-scope changes instead.
- Re-run affected checks after any design adjustment. In the completion report, identify patterns retained, changed, or recommended for later work, with a short rationale. If no change is needed, state why.

## 5. Scientific computing and performance

- Treat mathematical correctness, numerical accuracy, and reproducibility as requirements. Preserve conventions for indexing, units, shapes, dtypes, basis ordering, normalization, and tolerances.
- Distinguish exact algorithms from approximations. Document assumptions, error criteria, and relevant scaling when introducing or changing numerical algorithms.
- Avoid unnecessary allocations, copies, intermediate arrays, repeated conversions, and Python–Rust boundary crossings. Do not sacrifice correctness or readability for speculative micro-optimizations.
- Keep performance-critical kernels separate from orchestration where appropriate. Preserve ownership, lifetimes, layout, and thread-safety guarantees at native-language boundaries.
- Establish a correctness baseline before optimizing. Use representative benchmarks or profiles to justify performance claims; report the conditions and limitations of measurements. Never invent benchmark results.

## 6. Testing and verification

- Add or update tests for new behavior, bug fixes, edge cases, and relevant failure modes. For bug fixes, prefer a regression test that would fail before the fix.
- Test observable behavior and invariants rather than incidental implementation details. Do not weaken existing tests merely to make them pass.
- For numerical algorithms, use analytical cases, trusted reference implementations, or independent consistency checks as appropriate. Select meaningful absolute and relative tolerances; use reproducible random seeds where appropriate.
- For mixed-language changes, test the public Python interface as well as the underlying Rust implementation when both are affected.
- Run the repository's configured checks for the changed scope. Start with focused checks and expand to broader tests as appropriate. CI and project-specific commands take precedence over the examples below.

| Check | Rust examples | Python examples |
| --- | --- | --- |
| Formatting | `cargo fmt --all -- --check` | `ruff format --check .` |
| Linting | `cargo clippy --workspace --all-targets` | `ruff check .` |
| Compilation / type checking | `cargo check --workspace` | `mypy` with configured targets |
| Tests | `cargo test --workspace` | `python -m pytest` |
| Documentation | `cargo doc --workspace --no-deps` | Configured documentation build and doctests |

Use the appropriate feature flags, targets, package selections, and environments for the project. Do not assume all features are compatible or install new tooling merely to match this table. If a check is unavailable or blocked, report the reason and run suitable available alternatives. Never claim that a check passed unless it was actually executed successfully.

## 7. Documentation

- Follow `DOCUMENTATION_GUIDELINES.md` for all documentation-related changes. Use ASD-STE100 Simplified Technical English and the project's additional vocabulary, punctuation, and ASCII-only prose requirements.
- Do not use the prohibited word listed in that guide, semicolons, colons, em dashes, or special Unicode characters in documentation prose. Preserve syntax required for code, markup, links, and documentation parsers. Write mathematical expressions with the project's supported Markdown/LaTeX or equivalent math markup, not Unicode symbols.
- Update affected docstrings, public API documentation, examples, and user-facing guides in the same change as the behavior they describe.
- Explain contracts, assumptions, invariants, mathematical reasoning, and non-obvious decisions rather than restating code.
- Keep documentation concise, technically precise, and consistent with established repository terminology. Do not add boilerplate comments or redundant explanations.
- Verify documentation examples and links as appropriate. Clearly distinguish demonstrated behavior from unverified claims.

## 8. Completion criteria

Before reporting completion:

- Review the final diff for correctness, scope, consistency with the guidelines, and unintended changes. Complete the architecture review for every substantial public API feature before reporting completion.
- Confirm that the implementation satisfies the requested behavior, relevant documentation is current, and appropriate tests and checks have been run where possible.
- Summarize the actual changes and any important design decisions. Report verification commands and their outcomes, including failures, skipped checks, and environmental blockers.
- Identify remaining limitations, compatibility concerns, and unresolved issues. Do not claim completeness, correctness, or performance beyond the evidence available.
- Do not commit, push, publish, or perform destructive repository operations unless authorized by the user.
