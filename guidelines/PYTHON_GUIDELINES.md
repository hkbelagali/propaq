# Python coding guidelines

Instructions for coding agents implementing, modifying, or reviewing Python code, including scientific libraries and native extensions. Read `DOCUMENTATION_GUIDELINES.md` for docstrings and public documentation.

## 1. Scope and precedence

- Inspect `pyproject.toml`, supported Python versions, package layout, dependency configuration, linter/formatter/type-checker settings, tests, and CI before editing.
- Respect existing project conventions and compatibility requirements. PEP 8 explicitly allows project-specific style to take precedence. Do not make unrelated formatting or modernization changes.
- Use language and library features supported by the project's minimum Python version; check dependency versions as well. Do not silently raise the minimum supported version.
- Prefer a straightforward, maintainable implementation. Do not add design patterns, compatibility layers, decorators, or configuration without a real use case.
- PEP 8 and PEP 20 are the baseline for code style and design philosophy; the typing specification and Python documentation define applicable language/library behavior. Additional rules below are coding-agent defaults, not universal Python requirements.

## 2. Formatting and naming

- Use four spaces for indentation. Use the project's formatter (e.g., Ruff or Black). PEP 8's baseline is 79 characters for code and 72 for prose in comments/docstrings; a project may select a different consistent limit.
- Use `snake_case` for functions, methods, variables, and ordinary module names, `CapWords` for classes, and `UPPER_CASE` for constants. Use concise lowercase package names. Avoid ambiguous single-character names unless conventional in the mathematical context.
- Use `self` and `cls` for instance and class methods. Use a leading underscore for non-public names; use double-leading underscores only for intentional name mangling. Do not invent names of the reserved `__dunder__` form.
- Use spaces around operators and after separators according to the formatter. Avoid manual column alignment. Follow the formatter's quote conventions rather than rewriting equivalent literals.
- Use blank lines to distinguish top-level declarations and logical sections. Keep related operations together.
- Prefer descriptive names that express semantics: `energies`, `orbital_indices`, `num_samples`, not generic names like `data2` or `process_stuff`. Conventional short mathematical symbols are appropriate when their meaning is clear.

## 3. Imports, packages, and modules

- Group imports in standard-library, third-party, and local-package groups. Use the configured import sorter. Prefer absolute imports; explicit relative imports are fine within a cohesive package.
- Avoid wildcard imports outside deliberate re-export mechanisms. Use explicit imports and an intentional public namespace. Define `__all__` when it usefully specifies an export contract.
- Avoid circular dependencies by extracting shared responsibilities or correcting dependency direction. Do not use local imports as a blanket workaround; use them when optional dependencies, startup cost, or a documented cycle warrants it.
- Avoid substantial computation, file I/O, network requests, or global configuration at import time. Use `if __name__ == "__main__":` for script execution.
- Keep modules cohesive. Separate reusable algorithms from CLI, I/O, and presentation. Do not create a class, package, or file for every trivial function.
- Do not manipulate `sys.path` to conceal packaging problems. Install the package in the project's development environment and test the installed import path when appropriate.

## 4. Idiomatic expressions and control flow

- Use iteration over values by default; use `enumerate` when positions matter and `zip` for parallel iteration. Check matching lengths or use `zip(..., strict=True)` on supported Python versions if truncation is invalid.
- Prefer comprehensions for simple transformations, generator expressions for streaming reductions, and ordinary loops for complex branching or mutation.
- Use built-ins (`sum`, `min`, `max`, `any`, `all`, `sorted`) when they express the operation. Avoid reimplementing standard functionality.
- Use `is None` / `is not None` for `None`, equality for value comparisons, and truth testing for ordinary emptiness where it has the desired semantics. Do not conflate absent values with valid `0`, `False`, or empty containers. NumPy arrays require explicit size checks or reductions rather than ambiguous truth tests.
- Use `isinstance` for runtime type checks when needed; avoid exact-type comparisons unless subclasses must deliberately be excluded.
- Use early returns to simplify complicated conditional nesting. Avoid clever chained expressions and side effects in comprehensions.
- Prefer f-strings for ordinary interpolation when supported; use parameterized logging calls when formatting can be deferred. Use structured parameters rather than interpolation for SQL or other interfaces that require escaping.
- Use unpacking and tuple assignment when they clarify relationships. Do not compress several logically distinct operations into one line.

Example (direct iteration with explicit input contract):

```python
from collections.abc import Sequence


def dot(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    if len(lhs) != len(rhs):
        raise ValueError("lhs and rhs must have the same length")
    return sum(x * y for x, y in zip(lhs, rhs))
```

For a numerical array library, use the appropriate native operation and document dtype, dimensions, and accumulation semantics instead of assuming this Python loop is an optimized kernel.

## 5. Data structures and function design

- Use lists for ordered mutable sequences, tuples for fixed records or immutable sequences, dictionaries for key-value lookup, and sets for unique membership. Use `deque`, `Counter`, `defaultdict`, `heapq`, and other standard tools where their operations fit.
- Use a `dataclass` for structured records when generated methods are useful; prefer a plain function over a stateless class used only as a namespace. Use enums for finite named alternatives.
- Do not assume immutable containers make their members immutable. Use `default_factory` for mutable dataclass defaults; never use a mutable default argument unless shared state is deliberate and documented.
- Distinguish mutation from pure transformation. Follow familiar Python conventions for in-place operations; do not return `self` from an ordinary mutating method just to create fluent syntax.
- Keep functions focused. Extract helpers for independently meaningful operations or genuinely repeated logic; do not introduce a wrapper that only renames an existing call without a reason.
- Use keyword-only parameters when they avoid ambiguity (e.g., tolerances, flags, optional algorithm settings). Use positional-only parameters only when beneficial to the public contract. Keep signatures explicit instead of accepting unrestricted `**kwargs` without purpose.
- Avoid excessive reliance on globals and hidden mutable state. Pass dependencies and state explicitly where it helps reasoning and testing.
- Use `pathlib`, `collections`, `itertools`, `functools`, and context managers where appropriate; avoid third-party equivalents without a substantive benefit.

## 6. Classes, protocols, and API design

- Follow ordinary Python object semantics. Prefer direct attributes or properties over boilerplate getter/setter methods. Use properties for attribute-like operations, not expensive or surprising computations.
- Prefer composition to inheritance used solely for code sharing. Actively identify meaningful class families and extension interfaces. Use abstract base classes to enforce nominal subclass contracts and shared lifecycle rules. Use protocols for structural interfaces. See the detailed rules below.
- Implement special methods only when their behavior matches Python's data model. For unsupported binary operations or comparisons, return `NotImplemented` where the protocol requires it rather than raising `NotImplementedError` indiscriminately.
- Preserve equality and hashing invariants. Mutable value-based objects ordinarily should not be hashable. Keep `__repr__` useful for debugging and avoid expensive work or secret disclosure in representations.
- Keep internal state and helper interfaces non-public unless callers need them. Avoid exposing implementation detail as a contractual attribute.
- Keep public behavior stable, including defaults, parameter names used by callers, exceptions, iteration order when promised, array shape, and mutation behavior. Do not silently change interfaces to simplify a private implementation.
- Avoid runtime reflection, monkeypatching, custom metaclasses, and dynamic code generation for ordinary application design. Use them only when essential to the requested functionality.

### 6.1 Abstract base classes and interface design

Use abstract base classes (ABCs) thoroughly wherever a meaningful nominal interface or an extensible class family exists. In particular, evaluate ABCs for algorithm implementations, simulator backends, optimizers, serializers, data sources, and plugin APIs. Do not wait for a large inheritance hierarchy if an extension contract is already a real requirement. Do not introduce an ABC for every concrete class.

- Derive from `abc.ABC` and use `@abstractmethod` for every operation that a concrete subclass must implement. Use abstract properties and abstract class or static methods when the contract calls for them. Put `@abstractmethod` innermost when combining decorators.
- Prefer `ABC` over custom metaclasses. Use `collections.abc` interfaces when an existing standard contract fits. Avoid redundant project-specific equivalents of standard interfaces.
- Keep the abstract interface small, cohesive, typed, and stable. Document semantic requirements, expected exceptions, mutation, and invariants. Subclasses must be substitutable for the base type. Do not expose backend-specific implementation details in the base contract.
- Put common validation, shared state, lifecycle management, and orchestration in concrete base methods when these behaviors must be consistent. Use the template method pattern for an invariant workflow with abstract implementation hooks. Do not call subclass-overridable hooks from base initialization before subclass state is ready.
- Mark required hooks abstract instead of using ordinary methods that raise `NotImplementedError` only after construction. An abstract method can have a useful shared implementation for subclasses to invoke with `super()`. Do not add empty concrete stubs that appear to satisfy a contract.
- Use explicit subclassing for project-owned nominal interfaces. Virtual registration with `ABC.register` does not enforce abstract implementations or inherit base methods. Avoid `__subclasshook__` unless structural runtime membership is an intentional requirement.
- Use `typing.Protocol` for structural interfaces, particularly external implementations that should not have to inherit from a project class. `@runtime_checkable` tests member presence rather than signature or semantic correctness. Use a typed callable for single-operation strategies when an object interface is unnecessary.
- ABCs enforce completion of abstract members during normal subclass instantiation, not compatible signatures or behavior. Use static type checking, `@override` when supported by the project, and shared behavioral tests for all concrete implementations.
- Avoid deep hierarchies, unnecessary multiple inheritance, and base classes that accumulate unrelated optional methods. Prefer composition for independent capabilities. Keep shared state and invariants explicit.
- Test that incomplete subclasses cannot be instantiated, all supported concrete implementations meet the same contract, and shared base behavior works for every implementation. Treat adding a mandatory abstract member to a public base class as a possible breaking change for external subclasses.

Illustrative ABC with a template method and required hooks:

```python
from abc import ABC, abstractmethod


class Solver(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    def solve(self, size: int) -> float:
        if size <= 0:
            raise ValueError("size must be positive")
        return self._solve(size)

    @abstractmethod
    def _solve(self, size: int) -> float:
        ...


class ExampleSolver(Solver):
    @property
    def name(self) -> str:
        return "example"

    def _solve(self, size: int) -> float:
        return float(size)
```

This example shows structure, not a numerical solver algorithm. Production public interfaces must document their contracts and implementations must perform the real operation.

### 6.2 Creational patterns

Evaluate creational patterns for new classes and object construction workflows. Use the most appropriate pattern whenever it improves correctness, readability, extensibility, or separation of responsibilities. Python has keyword arguments, first-class functions, and dataclasses, so use these facilities instead of mechanically copying Java-style patterns.

| Pattern | Purpose and selection | Idiomatic Python implementation |
| --- | --- | --- |
| Direct constructor | Create a known concrete type with straightforward settings. | `__init__`, keyword-only arguments, or a dataclass. |
| Named constructor | Construct the same type from different input forms. | `@classmethod` methods such as `from_config` or `from_array`, returning `cls(...)` when subclass construction is supported. |
| Simple factory | Select an implementation from a configuration or runtime condition. | Module-level function returning an ABC, protocol, or concrete result. |
| Factory method | Allow a subclass or strategy to customize creation in a common workflow. | Abstract or overridable instance/class method on the relevant base class, or an injected callable. |
| Abstract factory | Construct a coherent family of related objects. | Small factory ABC with required creation methods, or a protocol if external structural implementations are expected. |
| Builder | Collect complex settings or perform staged construction before validation. | A dedicated builder or configuration dataclass with a terminal `build()` method. |
| Prototype | Derive a new object from an existing template. | `dataclasses.replace`, `copy.copy`, `copy.deepcopy`, or an explicit domain-specific copy method. |
| Dependency injection | Supply collaborators to isolate construction policy and simplify tests. | Constructor or function parameters annotated with the relevant ABC, protocol, or callable type. |
| Singleton / lazy initialization | Share a resource when a single instance or lifecycle is a real requirement. | Explicit application-owned instance or a controlled module-level resource. |

- Prefer direct construction or keyword arguments for small classes. Use a dataclass for configuration records with well-defined fields, and `default_factory` for per-instance mutable defaults. Do not create a builder solely to replace a clear signature.
- Use named class methods for alternative construction of the same type. Use a factory function when selecting among different product types. Avoid surprising `__new__` overrides that return unrelated types.
- Use factory ABCs when several creation operations must vary together or an explicit nominal extension contract is useful. For one operation, a function or callable is usually enough. Avoid factory hierarchies that merely wrap constructors.
- For runtime selection, validate explicit choices and fail with a clear exception for unknown keys. Use a registry only when registration or plugin discovery is required. Do not scatter identical selection logic across callers.
- For builders, distinguish required and optional settings, define the defaults, and validate cross-field constraints before returning the product. Keep unfinished state private to the builder. Document whether the builder can be reused and whether the product shares mutable state with it.
- Fluent methods that return `self` are acceptable for deliberate builders. Do not make unrelated in-place methods fluent by default. Use `Self` for subclass-preserving returns where the supported Python version and actual contract permit it.
- Define shallow versus deep copy semantics for prototype operations. Never deep-copy locks, native resources, devices, or large arrays blindly. Explicitly control aliases and mutable state.
- Prefer injected dependencies to global singletons. Where shared resources are essential, document their lifetime, thread/process behavior, initialization failures, and test isolation. Do not assume a module global is unique across processes.
- Test construction invariants, defaults, invalid settings, each factory implementation, and builder reuse or copy semantics when applicable. Keep creation interfaces aligned with type hints and public documentation.

### 6.3 Post-feature architecture review

Follow the mandatory review in `AGENTS.md` after every substantial public API addition. Re-evaluate ABC and protocol boundaries, subclass substitutability, factory and builder selection, composition, dependency direction, shared validation, and native-extension boundaries. Apply focused changes when justified, preserve compatibility, and report the review outcome before completion.

## 7. Type annotations

- Annotate new public functions and methods, including return types, and important internal boundaries. Follow the repository's typing coverage and checker settings.
- Use built-in generics (`list[T]`, `dict[K, V]`) and `X | None` when supported by the project's Python version and annotation evaluation strategy. Do not automatically modernize older compatible code.
- Annotate inputs according to the operations required: `Iterable[T]` for single-pass traversal, `Sequence[T]` for indexing/length, `Mapping[K, V]` for read-only mapping access. Use concrete return types when a concrete guarantee matters.
- Use a `TypeVar` or modern type-parameter syntax when preserving a type relationship is important. Use `Protocol` for structural contracts and `TypedDict` for dictionaries with a fixed schema when appropriate.
- Use `None` unions for truly optional values. Avoid unbounded `Any`, broad unions, and casts that conceal missing type information. A cast does not validate a value at runtime.
- Avoid type-ignore comments as a shortcut. If unavoidable because of an external typing limitation, use the narrowest checker-specific suppression and explain it.
- Type hints are not runtime validation. Validate untrusted data and native-extension boundaries independently. Do not add unnecessary runtime type checks to purely internal typed code.
- For packages distributing inline types, follow the typing distribution specification and include `py.typed` where required. Keep `.pyi` stubs aligned with the runtime API, especially for compiled extensions.
- Do not introduce an additional type checker if the repository already uses one. Resolve errors using the configured checker and supported Python versions.

## 8. Exceptions and resource handling

- Use exceptions for invalid input, failed operations, and conditions that callers need to diagnose. Use `ValueError`, `TypeError`, `KeyError`, or other built-in exceptions when their meaning fits; define domain-specific errors when callers need to distinguish them.
- Catch the specific exceptions that can be handled meaningfully. Keep `try` blocks narrow so unrelated failures are not accidentally intercepted.
- Do not use bare `except:` or indiscriminate `except Exception: pass`. Broad catches belong at justified boundaries, with correct propagation, reporting, or cleanup.
- Use `raise ... from exc` when translating failures and preserving the cause. Suppress displayed context with `from None` only when deliberately improving the public error presentation.
- Do not return fake success, NaN, empty output, or fabricated defaults to conceal a failure. Do not log an exception and then continue in an invalid state.
- Use `with` for files, locks, transactions, and other context-managed resources; use `try/finally` or `ExitStack` when cleanup requires it. Specify an appropriate encoding for text I/O.
- Do not use `assert` for required runtime validation: Python may remove assertions under optimization. Use explicit validation and exceptions instead.
- Prefer attempting an operation and handling its specific failure when that is simpler and race-safe (EAFP); validate first when it avoids expensive work, ambiguity, or an unsafe boundary. Neither style is an absolute requirement.
- Use the project's logging conventions. Libraries should not configure global logging or print unsolicited progress; applications may configure logging at their entry point.

## 9. Performance and scientific computing

- Establish correctness and a baseline. Use `timeit`, `cProfile`, or the project's profiling tools before making performance claims. Compare equivalent workloads and numerical accuracy.
- Improve the algorithm, data representation, and asymptotic complexity first. Avoid allocating unnecessary collections, repeated conversions, and repeated expensive computation in hot paths.
- Use generators when lazy, single-pass iteration is appropriate. Do not make an API lazy merely to save a negligible allocation if callers expect reusable materialized data.
- For numerical kernels, use NumPy/SciPy or the established native backend when suitable. Vectorize meaningful operations, not merely code syntax; `numpy.vectorize` is primarily a convenience interface rather than a native speed optimization.
- Consider intermediate arrays, broadcasting size, sparse/dense representation, memory layout, and allocation cost. Avoid creating enormous temporary arrays just to remove a Python loop.
- Distinguish copies from views. Basic NumPy slicing often produces views, advanced indexing produces copies, and reshape may do either. Do not mutate an input through a view unless the API explicitly allows it.
- Use `np.asarray` where reusing compatible input is appropriate; use an explicit copy when independent storage is required. Confirm behavior under the supported NumPy versions.
- Validate array shape, dtype, memory order, and domain assumptions at appropriate boundaries. Avoid repeated checks in inner loops when an outer check already guarantees the same invariant.
- Make numerical precision, units, tolerance, NaN/Inf behavior, and random-number policy deliberate. Use meaningful dtypes; do not silently downcast precision or clip valid values.
- Compare floating-point results with justified absolute and relative tolerances, not blanket equality or arbitrary large tolerances. Check near-zero values and poorly conditioned cases.
- Use explicitly seeded random generators in reproducible tests; prefer a passed generator when users need reproducibility or independent streams. Do not reset global random state inside a library without an explicit contract.
- Avoid accidental oversubscription from nested thread pools, BLAS, native extensions, and process workers. Measure thread scaling with representative input sizes.
- For accelerators, account for host-device transfers, compilation/warmup, and synchronization in benchmarks. Do not claim end-to-end speedups using incomparable timings.

## 10. Concurrency, async, and native extensions

- Use concurrency only when the workload requires it. Select threads, processes, async I/O, or native parallelism based on actual workload and supported interpreter configuration.
- Keep blocking CPU-bound work out of event-loop threads when it would prevent responsiveness. Do not wrap a synchronous algorithm in async syntax without a reason.
- Avoid unsynchronized shared mutation. Do not assume the GIL makes compound operations atomic or that all supported Python builds have the GIL enabled.
- Handle cancellation, worker exceptions, and resource cleanup explicitly. Do not silently abandon work or lose exceptions from background workers.
- For Python–Rust interfaces, make the Python layer responsible for a natural Python API and the Rust layer responsible for native computational work where appropriate. Avoid duplicating the same validation in every inner-loop call.
- Prefer batch operations to many small boundary calls. Avoid converting native arrays to Python lists only to recreate native arrays on the other side.
- Preserve array ownership, lifetime, strides, writability, and dtype. Do not advertise zero-copy unless the actual code path guarantees it. Use a copy when it is needed for correctness or ownership.
- Translate native failure into suitable Python exceptions. Keep compiled-extension signatures, type stubs, docstrings, and actual behavior synchronized.
- Test installed extension modules, wheel builds, and supported platform/interpreter combinations according to the repository's release policy.

## 11. Packaging and dependencies

- Use the project's existing build backend, environment manager, and dependency workflow. For modern packaging, keep appropriate build metadata and tool configuration in `pyproject.toml`.
- Respect `requires-python`, dependency constraints, optional extras, and the repository's lockfile policy. Do not confuse runtime dependencies with development/test dependencies.
- Add dependencies only when they provide meaningful functionality; consider maintenance, compatibility, licensing, and installation cost. Do not add packages for a trivial standard-library operation.
- Avoid importing optional dependencies unconditionally at package import time when they are meant to be optional. Give a clear error at the relevant feature boundary.
- Do not perform package installation, global environment mutation, or version upgrades from inside application/library code. Do not change build backends or lockfiles as incidental cleanup.
- Keep package exports, distribution contents, and metadata consistent. When changing packaging, verify an installed distribution, not just imports from the checkout.

## 12. Testing and verification

- Follow the existing test runner (e.g., pytest or unittest). Write a focused regression test for a defect and meaningful tests for new behavior.
- Test observable contracts, not private implementation details unless testing an internal invariant. Prefer small independent reference implementations for numerical algorithms.
- Cover typical inputs, boundaries, empty inputs, invalid values, error paths, mutation/aliasing, and supported dtype/shape combinations as applicable.
- Use parametrization for repeated cases when it improves clarity. Keep test fixtures deterministic, isolated, and limited to required setup. Use temporary directories for test I/O.
- Mock expensive or external dependencies at appropriate boundaries; do not mock the implementation being verified. Do not weaken assertions or mark real failures skipped merely to make CI green.
- Use numerical assertions with explicit tolerances when accuracy matters. Check exact properties separately (shape, dtype, particle count, symmetry, etc.). Include independent or analytic reference values where available.
- Test supported Python and dependency versions in the existing CI matrix. For a native backend, compare against a small Python/reference implementation and verify error translation.
- Run the project's prescribed checks. Example commands for a project using Ruff, mypy, and pytest (do not install or impose them if the project uses alternatives):

```sh
python -m ruff format --check .
python -m ruff check .
python -m mypy <configured-source-paths>
python -m pytest
```

- Substitute actual paths and configured environments. Run build and documentation checks when relevant. Do not suppress warnings or change checker configuration to conceal defects.
- Report commands actually run, results, and checks blocked by missing dependencies or environment constraints. Never present unexecuted checks as passing.

## 13. References

Primary Python/packaging sources:

- [PEP 8: Style Guide for Python Code](https://peps.python.org/pep-0008/) — style and naming; project conventions can take precedence.
- [PEP 20: The Zen of Python](https://peps.python.org/pep-0020/) — informational design principles.
- [PEP 257: Docstring Conventions](https://peps.python.org/pep-0257/) — baseline docstring conventions.
- [Python Language Reference](https://docs.python.org/3/reference/) and [data model](https://docs.python.org/3/reference/datamodel.html) — language and protocol semantics.
- [Python Standard Library](https://docs.python.org/3/library/) — supported operations and contracts.
- [Python tutorial: control flow](https://docs.python.org/3/tutorial/controlflow.html) and [errors and exceptions](https://docs.python.org/3/tutorial/errors.html).
- [Python Typing Specification](https://typing.python.org/en/latest/spec/) and [typing library guidance](https://typing.python.org/en/latest/guides/libraries.html).
- [Python Packaging User Guide: pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) — packaging metadata and configuration.

- [Python `abc` module](https://docs.python.org/3/library/abc.html) and [PEP 3119](https://peps.python.org/pep-3119/) for nominal abstract base classes.
- [PEP 544](https://peps.python.org/pep-0544/) and [typing specification for protocols](https://typing.python.org/en/latest/spec/protocol.html) for structural interfaces.
- [Python built-in `classmethod`](https://docs.python.org/3/library/functions.html#classmethod), [dataclasses](https://docs.python.org/3/library/dataclasses.html), and [copy](https://docs.python.org/3/library/copy.html) for native construction and copying facilities.
- [PEP 698](https://peps.python.org/pep-0698/) for the `override` decorator.

Creational pattern selection and the post-feature review are project engineering requirements. The language references describe the mechanisms used to implement them, not a universal mandate to use design patterns.

Ecosystem-specific official project documentation (not Python language standards):

- [NumPy: copies and views](https://numpy.org/doc/stable/user/basics.copies.html) and [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).
- [PyO3 performance guide](https://pyo3.rs/main/performance.html) — native bindings.
- [Ruff documentation](https://docs.astral.sh/ruff/), [mypy documentation](https://mypy.readthedocs.io/), and [pytest documentation](https://docs.pytest.org/) — optional development tools.

The rules on architecture, scientific computing, performance, tooling choices, and coding-agent verification are additional engineering defaults. Do not mistake them for requirements of PEP 8 or the Python language.
