# Define your own basis

A `Basis` subclass describes one operator term. It is an abstract base class.
Implement `n_bits`, `product`, `adjoint`, `weight`, `overlap`, and `conjugate`
with ordinary Python methods. Python prevents construction of a subclass when
one of these methods is missing. The compiler turns them into LLVM kernels for
the shared backend.

## Terms and sizes

```python
from propaq import BitMask, Pauli

z0 = Pauli(BitMask("00000010"))
assert z0.n_units == 4
assert z0 == Pauli(0b10, n_units=4)
```

A bitmask's width includes leading zeros. An integer alone cannot distinguish
an operator on one site from the same operator on a larger system, so integer
inputs require keyword-only `n_units`. Terms are immutable.

The initial layout contract is `n_bits = constant * self.n_units`. The compiler
uses this uniform layout for storage and dispatch, up to 4096 bits per term.

## Define an algebra

This small basis represents products of Z operators. Every supported gate
commutes with every term, so its conjugation action is the identity.

```python
from propaq import Basis

class ZString(Basis):
    @property
    def n_bits(self):
        return self.n_units

    def product(self, other):
        return self.with_bits(self.bits ^ other.bits)

    def adjoint(self):
        return self

    def weight(self):
        return self.bits.count()

    def overlap(self, state):
        return (-1) ** (self.bits & state.bits).count()

    def conjugate(self, generator, angle):
        return self
```

See `propaq/bases/pauli.py` for branching rotations and
`propaq/bases/dirac.py` for expansion-valued products and interacting actions.
These definitions use the same API available to custom bases.

Multiplying a term by a scalar constructs an expansion. Addition merges equal
keys. Return `0` for a zero product, or return a sum for a product such as
`f * f.adjoint() = identity - density`. Use `.product(other)` for operator
multiplication. Use `*` for scalar multiplication. `.adjoint()` applies to both
terms and expansions.

`conjugate` returns the full action $U^\dagger B U$. The backend handles distribution
across the observable, parallel routing, merging, and truncation. It does not
infer a general matrix exponential from the product method.

## Supported Python

Methods support numeric constants, local variables, helper methods, properties,
`if`/`else`, `range(start, stop)`, and iteration over `mask.subsets()`. Scalar
functions are in `propaq.math` (`sin`, `cos`, `sqrt`). Sized masks are in
`propaq.bits`. Source must be available to Python's inspection machinery.
Unsupported operations produce a compilation error naming the method and line.

Bitmask shifts operate across machine words and preserve logical width.
Slices pack the selected bits into a new sized mask. Complements affect only
active bits. `count`, `any`, `prefix_parity`, and `interleave` have the same
semantics in Python and compiled execution. Scalar integer operations use i64.
Keep intermediate scalar values in range. `.to_int()` is for masks fitting a
nonnegative i64, not for converting an arbitrary-width operator key.

Accessing `ZString.ir()` produces a verified xDSL module without invoking Cargo.
`print(ZString.ir())` shows its operations, functions, and structured control
flow. Boolean `and`/`or` preserve short-circuit evaluation in compiled code.
`ZString.compile()` returns a cached module backed by the shared native runtime.
`module.program(n_units)` specializes the xDSL module to a system size and
compiles it directly to LLVM. The first propagation requests this specialization
automatically. Later calls reuse its machine code. Basis compilation needs no
Rust toolchain or packaged source tree. `program.module_ir` exposes the optimized
LLVM assembly, and `print(ZString.ir())` exposes the semantic xDSL IR.

## Propagate

```python
from propaq import Circuit, Propagator, Rotation

observable = ZString(1, n_units=4)
circuit = Circuit([Rotation(ZString(2, n_units=4), angle=0.3)])
propagator = Propagator(basis=ZString, n_threads=1)
result = propagator.expectation_value(observable, circuit, initial_state=0)
assert result.expectation_value == 1
```

The circuit lists gates in forward order. The backend applies gates and layers
in reverse order. Noise damping occurs once per layer before its gates. A flat
list creates one layer per gate. Nested lists provide explicit layers.

`Circuit.from_qiskit(qc, basis=Pauli)` and `Circuit.from_cirq(circuit, basis=Pauli)`
reuse existing framework decompositions and construct terms through the public
API. Both also accept `Majorana`.

`propagate` returns an `Expansion`, including complex coefficients.
`expectation_value` returns real backend diagnostics and rejects a result with
a non-negligible imaginary part. Reference states use one bit per unit by default.
A basis can define
`n_state_bits` as a uniform multiple of `n_units` to pack qudit labels. This
width cannot exceed the operator-key width. Scalar class attributes used by
algebra methods become compile-time constants.

Custom bases use `complex128` coefficient storage by default. A basis whose
actions preserve real coefficients can declare `coefficient_dtype = "float64"`.
Pauli and Majorana do this. Complex initial coefficients automatically select
complex storage. A subclass that overrides methods must declare its own real
storage hint. Pass `dtype="float32"`, `"float64"`, or `"complex128"` to
`Propagator` to choose explicitly. Real storage rejects imaginary inputs or
action coefficients instead of discarding them.

## A Dirac example

```python
from propaq import Circuit, Dirac, Propagator, Rotation, WeightTruncator

n0 = Dirac(0b0011, n_units=2)
hop = Dirac(0b1001, n_units=2)
density_density = Dirac(0b1111, n_units=2)
circuit = Circuit([
    Rotation(hop, 0.7),
    Rotation(density_density, 0.9),
])
propagator = Propagator(
    basis=Dirac,
    truncation=WeightTruncator(1),
    n_threads=1,
)
result = propagator.expectation_value(n0, circuit, initial_state=1)
```

Dirac uses two bits per fermionic site. Values 0, 1, 2, and 3 mean identity,
creation, annihilation, and density. A diagonal generator is its canonical
string `eta`. Otherwise the generator is `eta + eta.adjoint()`. All rotations
use $U = \exp(-i \, \mathrm{angle} \, G / 2)$. The angle is
therefore twice the exponent parameter used for the same generator in the paper.

For number-conserving gates, observables, and an N-particle state, the paper
shows that terms with Dirac weight above N may be discarded exactly. The
example requests this cutoff explicitly. Do not assume the same guarantee for
arbitrary gates or noise channels.

## Policies and files

Pass existing `UniformNoiseModel`, `WeightTruncator`, `CoefficientTruncator`,
and `Logger` objects to `Propagator`. Compiled bases may additionally define
`keep(self)` and `noise_key(self)`.

For noise that mixes terms, define `noise(self, strength)` and enable it with
`BasisNoise(strength)`. This example applies amplitude damping to site zero,
with `strength` as a probability in `[0, 1]`.

```python
from propaq import BasisNoise, Pauli, Propagator
from propaq.math import sqrt

class DampedPauli(Pauli):
    coefficient_dtype = "float64"

    def noise(self, strength):
        if self.bits[0] == 1:
            return sqrt(1 - strength) * self
        if self.bits[1] == 1:
            return (1 - strength) * self + strength * self.with_bits(self.bits ^ 2)
        return self

propagator = Propagator(basis=DampedPauli, noise=BasisNoise(0.2), n_threads=1)
```

The backend applies this action once per layer before its gates in Heisenberg
order. `Circuit([[]])` requests one noise-only layer. It merges all emitted terms
before applying truncation. Emitted terms are not processed again in the same
layer. The noise method uses the same compiled operations as `conjugate`, with
no Python call per term. Its strength is a finite scalar. Its meaning belongs
to the channel. A basis without `noise` cannot use `BasisNoise`.

An expansion supports `.save(filename)`. Use `MyBasis.load_terms(filename)` to
reload it or `MyBasis.stream_terms(filename)` for lazy iteration. Files carry
the algebra identity and complex coefficients. Propagation methods also accept
`filename=` to save the evolved observable.

Pass `NativeNoiseModel` and `NativeTruncator` to use ABI plugins. Each compiled
propagator opens its own plugin instance using the supplied path and configuration.
Key-aware plugins receive the custom basis kind and the term's packed words.

For hybrid simulation, pass a propagated expansion to
`hybrid_expectation_value(expansion, mps)`. Define `local_dim` and a static
`local_matrix(label)` on the basis. Label zero must represent identity. Terms
whose local factors depend on other sites can override `tensor_product()` to
return one label per site and a scalar, as Majorana and Dirac do. Set
`tensor_bits_per_site` if those labels need a different width.

See the [compiler architecture](../architecture/compiler.md) for the current
scope of symbolic surrogates and performance validation.

## Symbolic circuits

Use the same basis terms and circuit with symbolic angle slots.

```python
from propaq import Parameter, SurrogatePropagator

observable = Pauli(2, n_units=1)
circuit = Circuit([Rotation(Pauli(1, n_units=1), Parameter(0))])
builder = SurrogatePropagator(basis=Pauli, n_threads=1)
model = builder.build(observable, circuit)
values = model.evaluate_batch([[0.2], [0.5], [0.8]])
numerical_circuit = circuit.bind([0.5])
```

Multiple gates may share a slot. Fixed numerical angles can appear alongside
symbolic angles. The model supports `evaluate`, `evaluate_batch`, and `save`.
`builder.load(path)` reloads it.

All symbolic actions use the general scalar tape, including Pauli, Majorana,
Dirac, and compatible real two-branch rotations. It supports expansion-valued
products and adjoints, complex observable coefficients and overlaps, arithmetic,
integer powers, and scalar sin/cos/sqrt. Symbolic angles must leave operator keys,
branches, and loop bounds independent of their values. Validation runs before
the surrogate model is built.

General models also offer `evaluate_complex` and `evaluate_complex_batch`.
`evaluate` rejects a non-negligible imaginary expectation. Parameters and
observable coefficients must be finite. Both representations support model
persistence and weight, frequency, coefficient, and simplification policies.
Frequency grades parameter-dependent scalar factors.
Coefficient cutoffs use conservative bounds on whole coefficients. `Simplify`
shares equivalent subexpressions.

`Circuit.from_qiskit(source, basis=Pauli, symbolic=True)` and `from_cirq` also
accept symbolic angles. Use `circuit.parameter_values({parameter: value})` to
obtain the model's angle slots, or `circuit.bind` with that mapping to run
numerically. Affine factors and offsets from framework decompositions are
retained. Both wrappers accept Majorana as well.

## Basis-specific optimizations

Pauli and Majorana declare the optional `clifford_frame` capability. For
noiseless runs without truncation, request it explicitly.

```python
propagator = Propagator(basis=Pauli, clifford_frame=True, n_threads=1)
```

The backend composes Clifford rotations into a tableau and transforms a later
non-Clifford generator through that frame. It materializes physical terms for
readout. When noise or truncation is configured, the public propagator uses the
general action path. `propagator.clifford_frame` reports whether the option is
active.

A custom basis can declare `clifford_frame = True` if it supplies a valid
two-bit Hermitian XOR algebra with fourth-root product phases and the supported
real cos/sin action. Structural checks run before compilation. Subclasses that
override algebra methods must declare the capability again. Bases with other
algebraic structures continue through the general backend. They would need a
different frame representation to gain an analogous optimization.


The [Weyl notebook](../examples/usage/11_custom_basis_qudit_weyl.ipynb) demonstrates
class constants, multi-bit reference states, JIT compilation, and shared backend
features. `Propagator.set_noise` and `set_truncation` retain the other run settings
and support the existing extrapolators. `noise` and `truncators` expose their
public specifications.


## Framework adapters and phased generators

Framework conversion produces public `Circuit` and `Rotation` objects directly.
A custom basis can define `lower_qiskit_gate(instruction, indices, *, n_units)` or
`lower_cirq_gate(operation, indices, *, n_units)` as a class method. Return a list
of groups containing `(basis_term, angle)` pairs or `Rotation` objects. Use
`Rotation` to retain a fixed generator phase. Angles may be affine
framework expressions when symbolic conversion is requested. Unsupported gates
should raise an exception. Pauli and Majorana reuse the shared gate registry and
decomposition helpers.

An algebra that needs a fixed complex generator phase may accept a fourth
`conjugate(self, generator, angle, generator_phase)` argument. Supply the value
with `Rotation(..., generator_phase=-1j)`. The phase is fixed at surrogate build
time. Bases with three-argument conjugation reject nondefault phases.

For Dirac, a nonpaired string eta generates `phase * eta + phase.conjugate() *
eta.adjoint()`. Phase `1` gives G-plus and `-1j` gives G-minus. Paired strings
use `phase.real * eta`. Rotations use `exp(-1j * angle * generator / 2)`.
This doubles the paper's angle for its `exp(-1j * theta * generator)` convention.
The `examples/usage/dirac_hubbard.py` script compares a two-particle lattice run
with an independently constructed particle-sector reference.

`SurrogatePropagator(..., noise=...)` accepts the same fixed noise policies as
numerical propagation and automatically selects the general scalar tape.
Noise runs once per layer, including empty layers. Parameter-dependent noise
strengths are not represented by angle slots.
