# Compiled operator actions

The instance-method API in `propaq.basis` is the compiler entry point. Native
Pauli and Majorana wrappers and surrogate builds use the same definitions as
the JIT API. `python -m propaq.compiler.regen` generates their Rust in
`crates/bases`. Custom Weyl propagation uses the same public API in the qudit notebook.

A public term has a basis type, a logical bitmask width, and a system size.
Its key is canonical within that space. An expansion maps terms to complex
coefficients. Basis multiplication may produce zero, one term, or an expansion.

## Compilation

`compiler.frontend` reads the source of ordinary instance methods and properties.
It produces typed expressions and structured assignments, branches, loops, and
returns. The value types are bitmask, integer, real, complex, boolean, term, and
expansion. It checks method signatures, operand types, return types, and
definite assignment across branches before building Rust. Errors identify the
basis, method, and source line.

`compiler.passes.kernel` lowers expansion returns to streaming emissions. The Rust
emitter fuses sums, scalar factors, and single-term products into callbacks.
Simple Pauli and Majorana actions need no temporary expansion allocation.
Expansion-valued locals and general products use materialized expansions.
Those products merge equal keys without applying lossy truncation internally.

Gate partial evaluation inlines straight-line helpers, proves mask widths and
integer bounds, and moves total generator/angle expressions into the gate context.
Potentially trapping operations remain behind their original guards. A proven
affine unchanged predicate enables an inverted-index scan and a selected kernel
without the redundant guard. Small operators keep a direct scan to avoid index
setup costs. These decisions depend on the IR, rather than basis names.

Cached masks with proven affine widths store only their words. The term kernel
reconstructs their width from the gate's system size, so compatible masks share
width metadata and redundant compatibility checks can disappear during compilation.

Alternating projections used only by counts or boolean tests fuse with compatible
bitwise expressions into masked word reductions. The same optimization applies
to ordinary algebra functions, including weight and overlap queries. Width proofs
prevent combining incompatible projections.

For supported binary linear predicates, the compiler transposes their operations
to construct an index mask directly. Shifts transpose to the opposite shift;
prefix parity transposes to suffix parity. Unsupported transposes retain the
per-bit probe, and predicates without an affine proof retain the general scan.

`compiler.build` builds a PyO3 extension against `propaq-core` and
`propaq-python`, enabling the symbolic bindings only for surrogate builds. The cache records
the algebra IR, generated Rust, dependency lockfile, build log, and a stamp of
the core, shared bindings, optional surrogate sources, and Python ABI. A file lock serializes builds of the same
algebra. There is no Python call per propagated term.

JIT builds use the host CPU unless flags are explicitly supplied. The cache stamp
records those flags, release-profile overrides, host features, and Python ABI.

The wheel bundles the canonical crate sources at build time. Source checkouts
compile directly against `crates/`.

The initial builder targets Linux/WSL. Builds use one Cargo job and a process
group memory guard. The guard limits aggregate resident memory to 1500 MiB,
terminates the group if available system memory falls below 768 MiB, and sets
a per-process virtual-memory ceiling. Builds launched by a guarded test run
stay in its process group and share its budget. The guard samples memory in
userspace.

## Backend contract

For a gate U and a term B_s, the compiled action emits the expansion

    U† B_s U = sum_t a(s, t) B_t.

The `Basis::HAS_ACTION` path in the shared engine invokes that action on a
snapshot of each source coefficient. Emissions enter the existing per-worker
routing buffers. Destination partitions merge equal keys, then apply truncation
and remove zeros. New terms are not propagated again within the same gate.

This path does not require a commutation character, a single-valued product,
a fixed branch count, or a Clifford tableau. A separate `RotationKernel` capability
provides the binary rotation and Clifford optimizations. General actions select
`NoRotation<Context>` and implement no dummy rotation methods. Neither path calls
a separate Python propagation loop.

Noise damping, thread pools, term files, streaming, progress reporting, and
logging use the shared backend. An optional `noise(self, strength)` method emits
an arbitrary expansion when enabled with `BasisNoise(strength)`. It runs once
per layer before its gates, using the same snapshot, routing, merge, and policy
rules as gate actions. A separate compiled adapter selects the noise kernel;
gate kernels do not acquire a per-term noise dispatch. Optional compiled `keep`
and `noise_key` methods connect to existing policies. Real expectation results combine complex
coefficients with complex overlaps before checking the imaginary part.

The operator index keeps sparse bit positions inline. Its overflow storage
promotes to a row-indexed array when most rows spill and returns to a map when
few spill. Routing, index construction, and expectation queries share this
storage path across bases.

One compiled algebra supports real and complex coefficient storage. Pauli and
Majorana default to float64; custom bases default to complex128. Complex initial
coefficients promote automatic storage to complex128. Explicit real storage
rejects imaginary inputs and propagation factors. The algebra kernels and cache
identity are independent of the selected storage type.

## Rust workspace

| Crate | Responsibility |
| --- | --- |
| `core` | Pure Rust algebra contracts, indexed storage, routing, policies, term IO, and runtime reporting. |
| `bases` | Generated built-in algebras and concrete numerical runners. |
| `surrogate` | Pure Rust symbolic builds, simplification, compiled readouts, and model persistence. |
| `hybrid` | Pure Rust local-operator and MPS contraction. |
| `python` | Shared PyO3 codecs, storage wrappers, circuit lowering, policies, progress, and surrogate/hybrid adapters. |
| `ext` | Native module registration, source packaging, and stub generation. |

`core` exports real `algebra`, `engine`, `storage`, `policy`, and `io` namespaces.
`engine::partition::TermSum` owns an active indexed partition;
`storage::terms::TermSum` holds boundary-facing sparse rows. They have separate
storage roles. Numerical and symbolic expansions share coefficient-generic
operations in `algebra::expansion`.

`Basis` describes general actions and readout. Its associated `Rotation` type
implements `RotationKernel` and shares its gate context. The engine resolves
this capability statically. Binary specializations implement the rotation
operations and may enable Clifford deferral; other algebras use `NoRotation`.
Arbitrary branch counts go through action emission, including the independent
Rust Weyl reference tests. There is no separate character-table propagation path.

The runtime accepts a `Progress` observer and fallible noise callbacks without
knowing Python. Boundary callbacks acquire the GIL and preserve Python exceptions
through the runtime error channel. Python coefficient conversion and circuit
parsing occur before the detached run. Native built-ins are small modules in
`python::builtin`, rather than separate propagation crates.
Their numerical width/coefficient instantiations compile in `bases`, keeping
large propagation kernels out of the Python binding compilation unit. Codecs
select those runners once per run; custom JIT bases retain generic dispatch.

JIT extensions use `propaq-python` with default features disabled. Optional
`surrogate`, `builtin`, and `hybrid` features select boundary components. Both
native and JIT entry points share streamers, execution configuration, real-model
bindings, circuit lowering, and phase-event serialization. Wheels bundle the
canonical dependency sources; no checked-in source mirror is maintained.

## Python package

| Module | Responsibility |
| --- | --- |
| `basis`, `bits`, `math` | Public operator terms, expansions, and elementary algebra operations. |
| `bases` | Python definitions of the built-in algebras. |
| `circuits` | Public circuits, parameters, rotations, and basis-specific circuit wrappers. |
| `circuits.adapters` | Framework lowering, custom gate registration, validation, and affine parameter conversion. |
| `compiler` | Typed frontend, IR, cached builds, and source regeneration. |
| `compiler.passes` | Analysis, optimization, capability proofs, and kernel lowering. |
| `compiler.codegen` | Numerical and symbolic Rust emission. |
| `propagators` | Numerical and symbolic execution, shared backend conversion, and policy conversion. |
| `datatypes`, `models` | Native term containers, framework conversions, and surrogate model wrappers. |
| `noise`, `truncation`, `extrapolators` | Public policies and extrapolation tools. |

Public circuits are imported from `propaq.circuits`, and propagators from
`propaq.propagators`. Top-level `propaq` imports expose the same classes. Backend
conversion stays private to `propagators`; framework adapters do not own execution.
Focused modules such as `hybrid` and `log_parser` remain standalone.

`python scripts/run_examples.py` runs every example script and notebook serially
under the memory guard. Notebook cells execute in an IPython process within the
guard's process group. Logs and executed notebooks are saved under `target/examples`.

## Initial scope

Pauli, Majorana, and Dirac definitions live in `propaq/bases`. The public
`Propagator` runs all three through the general action path by default. Qiskit lowering for Pauli
and Majorana reuses the existing decomposition code, then constructs public
terms and rotations.

Dirac implements the canonical local basis I, creation, annihilation, and
density from arXiv:2611.32902. Multiplication includes fermionic signs and the
contraction f f† = I - n. Its gate implementation exponentiates a density
projector or the Hermitian completion of a canonical string using finite
polynomials. Angles follow U = exp(-i angle G / 2).

The dense tests cover algebra, interacting actions, Kraus noise channels,
expectation values, thread counts, and the particle-number weight cutoff. They do not reproduce
the paper's large experiments.

`examples/usage/dirac_hubbard.py` validates a 2-by-3 Hubbard lattice with
12 fermion modes, two particles, complex horizontal hopping, and vertical
G-minus generators. Two Trotter steps contain 40 rotations. The shared backend
with weight cutoff 2 agrees with an independent 66-dimensional particle-sector
reference to absolute tolerance 2e-11: double occupancy is 0.766346162786, with
625 terms at the largest intermediate observable. The guarded run peaked at
836 MiB including compilation. This checks the same Trotter circuit in both
representations, rather than estimating its error against continuous evolution.

The zero-overhead target remains open. Guarded benchmarks use float64 storage,
random non-Clifford rotations, matching host-CPU release settings, and exclude
compilation and Python input conversion. Every case checks expectations and
live term counts. The same-checkout comparison uses three rounds of seven
samples per build. Each build runs in a fresh process, with build order
alternating by round:

| Basis | Units | Gates | Workers | General / native time | Opt-in rotation / native time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pauli | 65 | 28 | 1 | 1.003 | 0.966 |
| Pauli | 65 | 28 | 4 | 0.714 | 0.777 |
| Pauli | 65 | 34 | 1 | 1.064 | 1.073 |
| Pauli | 65 | 34 | 4 | 1.011 | 1.067 |
| Majorana | 65 | 28 | 1 | 1.064 | 1.036 |
| Majorana | 65 | 28 | 4 | 1.072 | 1.041 |
| Majorana | 65 | 34 | 1 | 1.077 | 1.016 |
| Majorana | 65 | 34 | 4 | 0.931 | 0.966 |

The native wrappers and opt-in rotation adapter now derive from the same Python
IR. Each column comes from a separate run with an alternating native baseline.
These random rotations do not measure the benefit of deferring a Clifford-heavy
circuit. Both variants remain workload-sensitive; the measurements do not
establish zero overhead.

An independent comparison with the pre-tracer native implementation at
`a8e0cba37` used three rounds of three measured samples for 65 units and 34 gates:

| Basis | Workers | Peak terms | Native ms | Action ms | Action / native time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pauli | 1 | 1,994,566 | 1159.685 | 433.802 | 0.374 |
| Pauli | 4 | 1,994,566 | 377.923 | 176.012 | 0.466 |
| Majorana | 1 | 436,347 | 245.185 | 103.779 | 0.423 |
| Majorana | 4 | 436,347 | 66.448 | 37.986 | 0.572 |

Historical gains include shared storage improvements and do not isolate IR
overhead. These workloads do not establish performance parity for arbitrary
algebras or Clifford-heavy circuits. The benchmark scripts and build controls
are documented in `benchmarks/scale/README.md`.

`compiler.passes.rotation` recognizes a real cos/sin action with an unchanged branch
and a signed XOR branch. It derives a rotation adapter from those expressions,
including the sine sign rather than assuming it from multiplication. The
existing symbolic coefficient tape runs this adapter through the shared engine.
General expansion-valued actions use `compiler.codegen.symbolic` and the core scalar
DAG instead. Its generated adapter emits complex symbolic factors through the
same scan, routing, merging, and reclamation machinery. The surrogate hook
contracts complex overlaps and compiles a flat, reusable scalar tape. Angle
values may affect scalar coefficients, but may not choose keys or control flow;
a conservative interprocedural dependency check includes loop-carried values.

General tapes preserve arithmetic, conjugation, trig functions, real square
roots, and integer powers. They support graded frequency pruning and structural
expression sharing. Coefficient pruning uses a conservative bound for a whole
coefficient. Tape evaluation and cleanup are iterative, and saved tapes validate
operand references, parameter indices, and finite constants when loaded.
The rotation specialization remains the default for compatible actions;
`generic=True` selects the general tape explicitly.

Custom bases can capture scalar class constants and specify a uniform
`n_state_bits` layout. Non-default state widths are recorded in the algebra IR
and forwarded through numerical, symbolic, and rotation adapters. The default
one-bit layout keeps existing built-in IR identities unchanged.

A basis can declare `clifford_frame = True` for the binary Hermitian XOR
algebra required by the tableau. The compiler checks the action, adjoint,
single-key fourth-root product, real overlap, and two-bit layout structurally.
This declaration asserts the algebraic laws of that representation; it does
not prove associativity for an arbitrary user program. Overrides clear inherited
capabilities unless the subclass declares them again.

`Propagator(..., clifford_frame=True)` enables the checked specialization for
noiseless runs without truncation. Other configurations retain the general
action path and its policy semantics. Surrogate specializations use the
existing symbolic loop, including its truncation pipeline. Context construction
receives the actual system size, including when a tableau combines generators.

Dirac supports fixed complex generator phases, including G-minus. The Hubbard
example validates a two-particle lattice against an independent sector reference.
Hybrid contraction through the instance API reuses the native MPS contraction kernel. Bases
provide local matrices and can override the mapping from a term to tensor
labels and a phase.
