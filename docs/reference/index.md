# API reference

Use the module reference for public classes, functions, and contracts.

- [`propaq.bases`](bases.md) defines operator terms, expansions, bit masks, and built-in bases.
- [`propaq.circuits`](circuits.md) defines rotations, circuit conversion, and gate registration.
- [`propaq.compiler`](compiler.md) provides direct access to the basis compiler.
- [`propaq.datatypes`](datatypes.md) provides named terms, term sums, and lazy file readers.
- [`propaq.extrapolators`](extrapolators.md) estimates zero-noise and zero-cutoff results.
- [`propaq.hybrid`](hybrid.md) contracts propagated observables with a `quimb` MPS.
- [`propaq.log_parser`](log_parser.md) reads the JSONL events written by `Logger`.
- [`propaq.models`](models.md) evaluates surrogate models and variational circuits.
- [`propaq.noise`](noise.md) defines damping and compiled noise policies.
- [`propaq.policies`](policies.md) compiles noise factors and truncation predicates from Python.
- [`propaq.propagators`](propagators.md) runs numerical and symbolic propagation.
- [`propaq.truncation`](truncation.md) sets the term limits applied during propagation.
- [`Logger` and `PropagationResult`](runtime.md) configure event logging and contain propagation results.

