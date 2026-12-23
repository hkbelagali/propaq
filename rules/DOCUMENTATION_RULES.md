# Documentation style rules

Instructions for coding agents writing and maintaining Rust and Python documentation, docstrings, comments, README files, tutorials, and API references. Documentation is part of the software contract and must match the implementation.

## 1. Scope and precedence

- Follow the repository's established documentation tooling, markup, terminology, docstring convention, and public API policy. Inspect neighboring documentation and build configuration before editing.
- Use PEP 257 for Python docstring fundamentals and the rustdoc Book and Rust API Guidelines for Rust documentation. Python's Developer Guide provides useful prose guidance for technical documentation but specifically governs CPython documentation.
- For scientific Python packages without a defined structured-docstring format, default to NumPy/numpydoc style. This is a project recommendation, not a PEP requirement. Preserve Google-style, Sphinx-style, or other established formats when present.
- Use Markdown for standalone Markdown files and Rust doc comments. Use the markup expected by the Python documentation builder (often reStructuredText for numpydoc/Sphinx). Do not assume all docstrings render Markdown.
- Document the changed behavior in the same patch. Do not rewrite unrelated documentation or duplicate entire guides to satisfy a local change.

## 2. Technical prose and tone

### 2.1 Mandatory controlled language

- Use ASD-STE100 Simplified Technical English (STE) for all English documentation prose, including README files, API references, docstrings, comments, tutorials, release notes, and mathematical explanations. Use the official [ASD-STE100 standard](https://www.asd-ste100.org/) and its current project-approved issue. Issue 9 was published in January 2025.
- Consult both parts of the standard. Use the writing rules and check the permitted words, meanings, and parts of speech in the dictionary. Use the permitted categories of technical names and technical verbs for software and scientific terminology. Define necessary technical terms and use them consistently.
- Use short, direct sentences with clear subjects and actions. Use active voice when possible. Use imperative instructions for procedures. Put prerequisites and conditions before actions when they affect the instructions. Separate procedural steps from explanations.
- Use the applicable STE sentence-length limits and other rules for procedures and descriptions. Split long sentences and noun groups. Do not rely on a generic readability score as a substitute for STE rules and dictionary checks.
- Do not claim formal STE compliance unless the applicable rules and vocabulary have actually been checked. Report unavailable references or validation tools.

### 2.2 Additional project language restrictions

These restrictions apply in addition to ASD-STE100. They are project requirements, not claims about what the standard prohibits.

- Do not use the word `genuinely` in documentation prose. Remove it rather than replacing it with another unnecessary intensifier. The literal in this instruction is an exception so the rule can be identified.
- Do not use semicolons, colons, or em dashes as prose punctuation. Use separate sentences, headings, or lists. Do not use double hyphens as a substitute for an em dash.
- Use ASCII characters in all authored documentation source prose. Do not use Unicode mathematical symbols, Greek letters, arrows, superscripts, subscripts, typographic quotes, nonbreaking spaces, or decorative characters. Use ASCII quotation marks and hyphens.
- Write mathematical expressions using the configured math markup. Use Markdown with supported LaTeX delimiters, LaTeX in `.tex` files, or reStructuredText math roles and directives in Sphinx/numpydoc. Do not use raw Unicode symbols or invent a math delimiter that the project's renderer does not support.
- Preserve required machine-readable syntax. The punctuation restrictions do not apply to code, identifiers, type annotations, URLs, Markdown table alignment, reStructuredText roles and directives, numpydoc parameter separators, `SAFETY` comment labels, or other parser-required syntax. Do not remove syntax from an example or link to satisfy a prose rule. Do not use these exceptions to introduce prohibited punctuation into ordinary prose.
- Preserve exact externally defined identifiers and literal data when necessary for correctness. If an exact quotation or external literal requires prohibited characters, use a reference instead when possible. Report unavoidable exceptions. Do not add non-ASCII decoration.
- These restrictions take precedence over generic prose preferences and existing informal style. Required renderer syntax and executable examples must remain valid.

### 2.3 General prose guidance

- Write directly, precisely, and concisely. Use familiar technical vocabulary and consistent terms. Define unfamiliar concepts, acronyms, or mathematical notation when they first matter.
- Prefer active voice and present tense where natural. Use imperative sentences for instructions and task-oriented summaries. State facts rather than making promotional claims.
- Avoid filler, inflated adjectives, excessive hedging, and stock AI phrasing (e.g., "seamlessly", "robust and powerful", "leverages cutting-edge", "it is worth noting"). Do not add generic introductions or conclusions that convey no information.
- Avoid describing a behavior as obvious, trivial, or easy. Describe the operation and its prerequisites instead.
- State conditions and scope. Distinguish "always", "by default", "may", "requires", and "for supported inputs". Do not claim a guarantee that the implementation does not provide.
- Use consistent terminology for the same concept. Do not interchange distinct scientific terms (e.g., orbital, spin orbital, qubit, and electron) for stylistic variation.
- Prefer short paragraphs and informative headings. Use lists for independent items, numbered steps for procedures, and tables for compact comparisons. Avoid excessive headings, nested lists, bold text, decorative icons, and horizontal rules.
- Use sentence case for headings by default, following established repository style where different. Use code formatting for identifiers, filenames, paths, commands, literals, and parameter names.
- Link with descriptive text, not "click here". Prefer stable official references and precise cross-references over generic hyperlinks. Verify links and do not invent citation details.
- Keep the document self-contained for its intended audience. Avoid references to a private conversation, coding-agent decisions, or instructions that readers cannot see.

## 3. What to document

- For public APIs, explain purpose, input requirements, return semantics, side effects, and conditions that affect correctness. Document public types, modules/packages, constructors, methods, and important constants or attributes.
- Describe what the API guarantees, not merely what the implementation happens to do. Mention implementation details only when they explain a limitation, cost, or guarantee useful to the caller.
- Document exceptions/errors, panic conditions, and caller safety obligations where applicable. Differentiate expected invalid input from bugs and environmental failures.
- Specify whether an operation mutates input, aliases existing memory, returns a copy or view, consumes ownership, writes files, starts work, blocks, or requires external resources when relevant.
- Document order, determinism, thread-safety, cancellation, device placement, supported dtypes/shapes, and feature availability if callers depend on them.
- State time and space complexity only when supported by the implementation or a documented analysis. Include assumptions, variable definitions, and distinctions such as expected, worst-case, amortized, or measured cost.
- Do not repeat the function signature in prose. Use names exactly as declared and explain semantics beyond the type information.
- For private helpers, add documentation when the contract, algorithm, invariant, or behavior is non-obvious. Do not generate boilerplate for self-explanatory assignments or trivial accessors.
- Mark experimental, provisional, deprecated, and internal interfaces clearly according to project policy. Do not promise backwards compatibility, future releases, or support levels without evidence.

## 4. Rustdoc conventions

- Use outer doc comments (`///`) for the item they precede. Use inner doc comments (`//!`) for crate/module overviews. Use normal `//` comments for implementation notes.
- Begin public item documentation with a brief standalone summary. Follow with a blank doc-comment line and further explanation if needed. Keep the opening useful in generated search results and summaries.
- Provide crate-level documentation explaining purpose, main entry points, important prerequisites/features, and a practical getting-started example.
- Explain parameter semantics and return behavior in prose where the signature is insufficient. Do not mechanically generate parameter and return sections that repeat Rust types.
- Use standard rustdoc headings when relevant. `# Examples`, `# Errors`, `# Panics`, `# Safety`. Include a section for every applicable category, not empty placeholder headings for inapplicable categories.
- In `# Errors`, explain when errors occur and their useful distinctions. In `# Panics`, document caller-observable panic conditions. In `# Safety`, state all obligations of callers of an unsafe interface, not merely "this function is unsafe".
- Add meaningful usage examples to public APIs. Examples can be shared in type or module documentation where that is clearer and avoids repetitive snippets. Prefer runnable doctests that exercise actual public names and behavior.
- Use intra-doc links such as `` [`Self::method`] `` or `` [`Type`] `` to connect related items. Check that links resolve under supported feature configurations.
- Use rustdoc code fences. Hide necessary scaffolding with `# ` only when it improves the example's focus. Use `no_run` for examples that cannot run in tests, `compile_fail` for intended compile errors, and `ignore` only with a real reason. Do not disable doctests merely to avoid fixing them.
- Use `?` or a clear, deliberate `unwrap` in examples according to the example's purpose. Do not present panicking production-style handling as the only way to handle a recoverable failure.

### Example - Rust public API

````rust
/// Returns the mean of a non-empty slice.
///
/// The result uses ordinary `f64` arithmetic and propagates NaN values.
///
/// # Errors
///
/// Returns [`EmptyInput`] if `values` is empty.
///
/// # Examples
///
/// ```
/// use example_crate::mean;
///
/// assert_eq!(mean(&[1.0, 3.0]).unwrap(), 2.0);
/// ```
pub fn mean(values: &[f64]) -> Result<f64, EmptyInput> {
    if values.is_empty() {
        return Err(EmptyInput);
    }
    Ok(values.iter().sum::<f64>() / values.len() as f64)
}
````

The crate name and `EmptyInput` type above are illustrative. In actual documentation, reference the real exported crate and error type. Never introduce fictional imports into a repository's doctests.

## 5. Python docstring fundamentals from PEP 257

- Use a string literal as the first statement of a documented module, class, function, or method. Use triple double quotes for consistency.
- Write the first line as a concise description of the operation. For functions/methods, prefer imperative wording such as "Return the mean of the values." rather than a signature or a third-person restatement.
- End summary sentences with punctuation. For a one-line docstring, keep opening and closing quotes on the same line. For a multiline docstring, place a blank line after the summary and put closing quotes on their own line.
- Document public modules, classes, functions, methods, and constructors as required by the project. Include module purpose, important exports, and usage where helpful. Document class semantics and important attributes in the project's chosen location without duplicating constructor documentation.
- Use exact parameter names. Describe the function's effect, inputs, output, side effects, exceptions, and usage restrictions where relevant. Do not include `self` or `cls` as ordinary user parameters.
- Use raw triple-quoted strings when literal backslashes (e.g., math notation) need to be preserved and the chosen string content permits it.
- Do not repeat type annotations verbatim in unstructured prose. Retain type declarations when the chosen docstring format or documentation tooling expects them. Keep documented and annotated types consistent.

## 6. Structured NumPy-style docstrings

Use this format for scientific Python when there is no existing structured style. Follow the official numpydoc format and the repository's validator rather than inventing new sections.

Typical section order (include only applicable sections). Summary, extended summary, `Parameters`, `Returns` or `Yields`, `Receives` if applicable, `Other Parameters`, `Raises`, `Warns`, `Warnings`, `See Also`, `Notes`, `References`, `Examples`. Class attributes and methods may use their relevant sections according to numpydoc's class rules.

- `Parameters`. List parameters in signature order. Use `name : type` followed by an indented semantic description. Include shape, dtype, allowed values, units, and default behavior when useful. Mark optional parameters and defaults consistently with the actual signature.
- `Returns`. Describe the actual result and its type, including shape, ordering, units, ownership, and meaning of tuple components as appropriate. Do not include a section simply to document a routine `None` return if it adds no information.
- `Yields`. Describe generated values rather than treating a generator as if it returned a materialized sequence.
- `Raises`. Name exception types and the conditions that cause them. Focus on relevant caller-facing failures rather than trying to list every conceivable internal exception.
- `Warns` lists warning classes and conditions. `Warnings` describes important cautions. Use them only when applicable.
- `See Also`. Link closely related functions or types with a brief reason when useful. `Notes`. Explain mathematical details, algorithms, assumptions, and complexity beyond the main contract. `References`. Cite actual supporting publications or documentation. `Examples`. Show practical behavior and realistic outputs.
- Use reStructuredText section underlines and math/cross-reference syntax supported by the configured tools. Do not put Markdown fences inside a numpydoc docstring unless the actual parser supports them.

### Example - Python numerical API

```python
import numpy as np
from numpy.typing import ArrayLike, NDArray


def normalize(values: ArrayLike) -> NDArray[np.float64]:
    """Return the input divided by its Euclidean norm.

    Parameters
    ----------
    values : array_like
        One-dimensional, finite, real-valued input.

    Returns
    -------
    numpy.ndarray
        A new float64 array of the same shape as `values`, with unit
        Euclidean norm up to floating-point rounding.

    Raises
    ------
    ValueError
        If the input is not one-dimensional, contains nonfinite values,
        has a zero norm, or its computed norm is not finite.

    Examples
    --------
    >>> normalize([3.0, 4.0])
    array([0.6, 0.8])
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("values must be a finite one-dimensional array")
    norm = np.linalg.norm(array)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("norm must be finite and nonzero")
    return array / norm
```

This illustrative example assumes input convertible to real float64 and uses ordinary NumPy norm computation. A production normalization API may require stable scaling for extreme magnitudes or additional input-type validation. Its documentation and tests must reflect those choices.

## 7. Comments and implementation rationale

- Use comments to explain non-obvious reasoning, constraints, mathematical identities, workarounds, and invariants. Avoid narrating a line whose purpose is already evident from the code.
- Keep comments adjacent to the logic they explain. Update or remove stale comments in the same patch.
- Never include historical context in comments or docstrings. Describe only the code as it is. Do not mention earlier implementations, removed or renamed code, the commit or version that made a change, or the reason that code moved or changed. Do not use a comparison with an older state, such as "now", "no longer", "previously", or "new". Put history in the commit message or in `CHANGELOG.md`. A citation of a paper is not historical context. A statement about an old file format or interface that the code supports is also permitted.
- Explain why an unusual implementation is necessary, including a reproducible issue or reference where relevant. Do not add an unsupported performance justification.
- Prefer clear names and code structure over comments that compensate for avoidable complexity.
- In Rust, place a specific `// SAFETY:` explanation near each unsafe operation. Explain how the actual program satisfies its preconditions. Do not merely restate that the operation is safe.
- Do not leave speculative TODOs, fake issue numbers, or comments promising unrequested future work. When a legitimate limitation remains, describe its impact and reference a real issue if available.
- Use normal code comments for internal rationale, not public docstrings that expose incidental implementation choices.

## 8. Scientific and mathematical documentation

- Use the math syntax supported by the repository for every mathematical expression that needs notation. Inspect the documentation build configuration, adjacent equations, and renderer before choosing delimiters.
- For a Markdown renderer that supports dollar-delimited LaTeX, use `$\alpha$` for inline math and `$$ ... $$` for display math. For reStructuredText, use the configured math role or directive, such as `:math:` or `.. math::`. In LaTeX files, use the project's established inline and display environments. These are syntax examples, not interchangeable formats.
- Use LaTeX commands such as `\alpha`, `\leq`, `\sum`, `\times`, `\dagger`, and `\rightarrow` inside supported math markup instead of Unicode characters. Use ordinary ASCII text outside math. For code identifiers and literal shapes, use code formatting.
- Check equations in the actual renderer when available. If the renderer does not support mathematics, use an unambiguous ASCII formula in a code span or block as a fallback. Report the limitation. Do not silently introduce a new renderer or dependency.


- Define every symbol used in a nontrivial equation. Keep indices, conventions, dimensions, and ordering consistent with code. Explicitly state zero-based indexing, tensor axis order, basis order, or spin conventions when they affect interpretation.
- State units and conversion factors. Distinguish dimensionless quantities from dimensional inputs. For complex-valued data, state conjugation and transpose conventions where relevant.
- Document array shapes using defined dimensions (e.g., `(n_samples, n_features)`), dtype requirements, precision, device constraints, sparsity/layout assumptions, and whether broadcasting is supported.
- Distinguish an exact algorithm from an approximation, a mathematical bound from empirical scaling, and theoretical error from floating-point error. Define any truncation threshold, convergence criterion, residual norm, or numerical tolerance.
- State preconditions such as Hermiticity, normalization, positive definiteness, conservation laws, or valid parameter regimes only when required. Explain how violations are handled or why callers must enforce them.
- For complexity, define variables and distinguish preprocessing, per-call cost, memory cost, and repeated-call/amortized cost. Include feature, sparsity, rank, or filling assumptions if relevant. Do not label a measured fit a proven bound.
- For benchmarks, include enough context to interpret results. Workload, implementation/version, hardware, thread count, precision, measurement method, and comparison baseline when known. State whether compilation, setup, transfers, or I/O are included.
- Cite original papers or official algorithm documentation when using a published method. Verify authors, titles, identifiers, and claims. Do not fabricate references, benchmarks, or accuracy guarantees.
- Prefer small reproducible examples with expected outputs or invariant checks. If a result depends on randomness, record the seed or explain the statistical behavior.

## 9. README and standalone guides

- Make the README explain what the project does and who it is for, followed by practical installation and a minimal working example. Include requirements, usage, documentation links, and license/contributing information when relevant.
- Separate getting-started instructions, task-oriented how-to guides, conceptual explanations, and detailed API reference when the project is large enough to benefit. A small library may use one coherent README.
- State prerequisites before commands. Supported language versions, required system libraries, feature flags, environment or build tools, and hardware limitations as applicable.
- Use fenced code blocks with appropriate language labels (`python`, `rust`, `sh`, `toml`). Keep executable commands separate from their sample output where copy-paste usability matters. Do not include shell prompts in copyable scripts.
- Use real package names, commands, paths, and flags. Mark placeholders clearly and explain substitution. Do not invent unsupported commands, configuration, performance claims, or installation methods.
- Use a single main heading per Markdown page by default, logical heading nesting, and relative links for repository-local documents where supported. Avoid generated walls of text, excessive badges, or redundant tables of contents for short files.
- Keep the main guide focused on stable interfaces. Move implementation internals, detailed benchmark methodology, and long mathematical derivations into linked technical documents when it improves navigation.
- Update changelog, migration guidance, and compatibility notes according to established policy when public behavior changes. Do not invent version numbers or release dates.

## 10. Examples and validation

- Examples should be minimal but complete enough to reproduce the demonstrated behavior. Include needed imports and realistic input. Do not use pseudocode unless clearly marked.
- Use deterministic data where practical. Show expected output, assertions, or meaningful invariants when examples demonstrate a claim. Avoid examples that pass simply because they execute without exercising important behavior.
- Keep examples safe to run. Use temporary locations for file operations where appropriate. Avoid destructive commands, credentials, real private endpoints, and unexplained large downloads or computation.
- Compile or execute examples using the repository's supported test environment. Use rustdoc doctests for Rust. Use Python doctest, pytest, or the project's documentation testing mechanism for Python examples when configured.
- Do not hide broken links, invalid markup, or nonworking examples using blanket suppressions. Fix the actual defect. Use narrow, justified exclusions for examples requiring unavailable external resources.
- Check documentation against the actual implementation, signatures, type stubs, exception behavior, and configuration. Confirm cross-references and rendered markup where possible.
- Typical Rust checks (adjust workspace, package and features).

```sh
cargo test --doc
cargo doc --no-deps
```

- For Python, use the configured docs build and example tests. For a Sphinx project that actually uses `docs/` as its source directory, an example strict build is.

```sh
python -m sphinx -W -b html docs docs/_build/html
```

- For numpydoc projects, use the configured docstring validation and Python doctest integration when present. Do not introduce a new documentation system solely to run these sample commands.
- Before completion, review all changed prose for STE vocabulary, grammar, sentence length, consistent technical terms, and the additional project restrictions. Inspect docstrings and comments inside code fences or source files as prose, even when the surrounding code is exempt.
- Scan changed documentation source for non-ASCII characters, the prohibited word, semicolons, colons, and em dashes. Separate prose violations from required syntax. Do not blindly replace punctuation inside code or markup. Check equations and the rendered document after corrections.
- Report which documentation checks were executed and which could not be run. Do not claim a successful build, tested example, resolved link, or verified benchmark without evidence.

## 11. References

- [ASD-STE100 official site](https://www.asd-ste100.org/) and [official downloads](https://asd-ste100.org/STE_downloads.html). Use the current project-approved writing rules and dictionary. The additional punctuation and ASCII requirements are project-specific.

Primary language/project sources.

- [Rustdoc Book. How to write documentation](https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html). Public item documentation, examples, and structure.
- [Rust API Guidelines. Documentation](https://rust-lang.github.io/api-guidelines/documentation.html). Crate-level documentation, examples, failure and safety conditions.
- [Rustdoc Book. Documentation tests](https://doc.rust-lang.org/rustdoc/write-documentation/documentation-tests.html). Executable examples and fence attributes.
- [Rust Style Guide](https://doc.rust-lang.org/style-guide/). Doc comments and formatting.
- [PEP 257. Docstring Conventions](https://peps.python.org/pep-0257/). Python docstring fundamentals.
- [PEP 8. Style Guide for Python Code](https://peps.python.org/pep-0008/). Comments and style conventions.
- [Python Developer's Guide. Documentation style](https://devguide.python.org/documentation/style-guide/). CPython technical-documentation conventions, adapted here as guidance.

Optional official ecosystem documentation.

- [numpydoc style guide](https://numpydoc.readthedocs.io/en/latest/format.html). Scientific Python docstring format, not a universal Python requirement.
- [Sphinx documentation](https://www.sphinx-doc.org/en/master/). Documentation tooling and markup for Sphinx projects.
- [Python doctest](https://docs.python.org/3/library/doctest.html). Executing interactive-style examples.
- [CommonMark specification](https://spec.commonmark.org/). Portable Markdown syntax. Repository renderers may add extensions.

The prose preferences, README structure, scientific documentation checklist, and coding-agent verification rules are additional project defaults. They are intended to make documentation useful and accurate, not to impose a single official style across all ecosystems.
