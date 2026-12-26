# Define your own basis

propaq allows users to define their own operator bases to conduct Heisenberg propagation in. 
This is done through the native xDSL + LLVM compiler. We note that propaq's built-in bases 
are also implemented using this mechanism. In this guide, we demonstrate how to implement the Majorana basis 
for fermionic systems. This is natively supported by the propaq framework, and the code below aims to illustrate the 
steps in defining custom bases. The code below can be found (almost verbatim) in the propaq source under `propaq/bases/majorana.py`!

## Required basis methods

We define custom bases by deriving from `Basis` and implementing its six abstract methods.
Each method describes one part of the operator algebra that propaq needs for propagation.
We list all six before implementing them individually.

| Method | What we must supply |
| --- | --- |
| `n_bits` | A property giving the number of bits used to store one term |
| `product(self, other)` | The operator product as a term, an expansion, or zero |
| `adjoint(self)` | The Hermitian conjugate as a term or an expansion |
| `weight(self)` | A nonnegative integer used by weight-based truncation and damping |
| `overlap(self, state)` | The diagonal matrix element in the packed reference state |
| `conjugate(self, generator, angle)` | The complete Heisenberg rotation of one term |

Python prevents us from constructing terms until all six are implemented.
We can also define helper methods for calculations shared by these implementations.
For Majoranas, we use helpers for the product phase and the commutation test.

## 1. Start the class

We begin with the imports and class declaration.
Save this block in `custom_majorana.py`.
Add the following method blocks inside this class, using the indentation shown.
We keep the file as ordinary Python source so that the compiler can inspect it.

```python
from __future__ import annotations

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin

from propaq.bases.pauli import Pauli


class Majorana(Basis):
    """
    A Majorana monomial with one site, or two Majorana modes, per unit.
    """
```

We represent one unit as one fermionic site with two Majorana generators.
A term on `n_units` sites uses `2 * n_units` bits.
Bit `j` selects generator $\gamma_j$, with zero-based indices.
The generators satisfy $\{\gamma_j,\gamma_k\}=2\delta_{jk}I$.
Products follow increasing generator index.
For `k` selected generators, we include the phase
$i^{\lfloor k/2\rfloor\bmod 2}$ to make each monomial Hermitian.

The implementations below match the methods in `propaq/bases/majorana.py`.
The Pauli import uses an absolute path so that our file can run outside the package.
We use that import only for the local matrices supplied to hybrid contractions.

## 2. Define the bit layout

We first implement the `n_bits` property.
Since each fermionic site contributes two Majorana generators, we need two bits per unit.
The layout must be a positive constant number of bits per unit.

```python
    @property
    def n_bits(self) -> int:
        """
        The width of the term key in bits.
        """
        return 2 * self.n_units
```

The base class supplies `self.bits` and `self.n_units` when a term is constructed.
It also checks that the key fits the declared size.

## 3. Implement operator multiplication

We next define how to multiply two monomials.
A Majorana generator appearing in both operands cancels because $\gamma_j^2=I$.
The remaining generators are therefore selected by the XOR of the two keys.

We also need the phase from restoring the canonical generator order.
The following helper includes both the Hermitian phases and the fermionic reordering sign.
`prefix_parity()` lets us count crossings without constructing a matrix.

```python
    def _phase_exponent(self, other: Majorana) -> int:
        """
        Return the exponent of i in the product phase.
        """
        result = self.with_bits(self.bits ^ other.bits)
        crossings = (self.bits & other.bits.prefix_parity()).count()
        return (
            ((self.bits.count() >> 1) & 1)
            + ((other.bits.count() >> 1) & 1)
            - ((result.bits.count() >> 1) & 1)
            + 2 * crossings
        )
```

We can then implement the required `product` method using this phase and the XOR key.
`with_bits` creates a term in the same basis and system size.
Multiplication by the scalar phase constructs an `Expansion`.

```python
    def product(self, other: Majorana) -> Expansion:
        """
        Multiply two Hermitian monomials.

        Args:
            other: The right operand.

        Returns:
            The product, with its phase and fermionic reordering sign.
        """
        return (1j ** (self._phase_exponent(other) % 4)) * self.with_bits(self.bits ^ other.bits)
```

For other bases, a product can emit several terms or return zero.
We use `.product(other)` for operator multiplication and `*` for scalar coefficients.

## 4. Implement the adjoint

Our phase convention makes each monomial Hermitian.
Its adjoint is therefore the same term.

```python
    def adjoint(self) -> Majorana:
        """
        Return the Hermitian conjugate, which is the monomial itself.
        """
        return self
```

A basis with non-Hermitian terms must instead return the appropriate term or expansion.
propaq uses the supplied adjoint when evaluating expansion-valued actions.

## 5. Define the weight

We next supply the weight used by `WeightTruncator` and weight-based damping.
The built-in Majorana implementation counts the Pauli support of the Jordan-Wigner image.
The calculation below includes the support of the Jordan-Wigner parity strings.

```python
    def weight(self) -> int:
        """
        Return the Pauli weight of the Jordan-Wigner image.
        """
        even = self.bits[0::2]
        odd = self.bits[1::2]
        single = even ^ odd
        occupied = even | odd
        string = single.prefix_parity() ^ single
        if single.count() % 2 == 1:
            string = ~string
        return (single | (occupied ^ string)).count()
```

We note that this weight is different from the number of Majorana factors.
The latter is `self.bits.count()`.
We use the same weight definition as the package implementation in this guide.

## 6. Implement reference-state overlaps

We now define the diagonal matrix element in a Fock state.
The reference state uses one occupation bit per fermionic site.
If a site has only one Majorana factor, the monomial changes its occupation and the diagonal element is zero.
For paired factors, we calculate the remaining sign from the occupation bits and our phase convention.

```python
    def overlap(self, state: BitMask) -> complex:
        """
        Return the diagonal matrix element in a Fock state.

        Args:
            state: The packed occupation bits.
        """
        even = self.bits[0::2]
        odd = self.bits[1::2]
        if (even ^ odd).any():
            return 0
        paired = even & odd
        empty = (paired & ~state.bits).count()
        return (-1) ** ((paired.count() >> 1) + empty)  # type: ignore[no-any-return]  # typeshed types int ** int as Any
```

The result can be complex for a general basis.
propaq combines these overlaps with the propagated coefficients to evaluate the observable.

## 7. Implement the gate action

The last required method is `conjugate`.
We supply the full action $U^\dagger B U$, where
$U=\exp(-i\theta G/2)$ for generator $G$, angle $\theta$, and term $B$.
Each Hermitian Majorana monomial satisfies $G^2=I$.
Commuting terms are unchanged, while anticommuting terms rotate into a two-term expansion.

We first add a commutation helper.
It uses the number of generators in each monomial and the number shared by both.

```python
    def commutes(self, other: Majorana) -> bool:
        """
        Return whether this monomial commutes with another monomial.

        Args:
            other: The other monomial.
        """
        return (self.bits.count() * other.bits.count() + (self.bits & other.bits).count()) % 2 == 0
```

We can then express the rotation using `cos`, `sin`, and the phase helper from step 3.

```python
    def conjugate(self, generator: Majorana, angle: float) -> Majorana | Expansion:
        """
        Apply `exp(-i * angle * generator / 2)` in the Heisenberg picture.

        Args:
            generator: The generator of the rotation.
            angle: The rotation angle in radians.

        Returns:
            The rotated term or expansion.
        """
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) - 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)
```

This completes the six required implementations.
The backend distributes this action over the observable and handles merging, truncation, and parallel execution.
It does not infer a matrix exponential from `product`.

## 8. Set storage and compiler capabilities

We can also supply class attributes for coefficient storage and optional optimizations.
Add these fields inside the same class.

```python
    coefficient_dtype = "float64"

    """
    The default coefficient storage type of the basis.
    """

    clifford_frame = True

    """
    Whether the basis supports the Clifford frame.
    """
```

Hermitian Majorana monomials preserve real coefficients under the rotations used here, so we select `float64`.
The Clifford frame is optional and requires an algebra and rotation form that pass the compiler checks.
Neither attribute replaces any of the six required methods.

## 9. Supply the hybrid tensor representation

The six required methods are sufficient for propagation.
We additionally provide the same hybrid-contraction interface as the built-in class.
It converts each monomial into local Pauli matrix labels and an overall phase.

We first declare the local dimension and reuse the existing local Pauli matrices.
Add these fields inside the class.

```python
    local_dim = 2

    """
    The dimension of the space of one site.
    """

    local_matrix = staticmethod(Pauli.local_matrix)

    """
    The function that returns the matrix of I, X, Z, or Y for a local label.
    """
```

We then implement `tensor_product()` to account for the Jordan-Wigner strings.
Add this method inside the same class.

```python
    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """
        Convert the monomial to local Pauli labels.

        Returns:
            The local matrix labels in site order and an overall phase.
        """
        labels, _ = super().tensor_product()
        output = [0] * len(labels)
        phase = 1j ** ((self.bits.count() >> 1) & 1)
        parity = False
        for site in reversed(range(len(labels))):
            local = labels[site]
            label = (0, 1, 3, 2)[local]
            if local == 3:
                phase *= 1j
            if parity:
                phase *= (1, -1j, 1, 1j)[label]
                label ^= 2
            output[site] = label
            parity ^= local in (1, 2)
        return tuple(output), phase
```

This method runs in Python for hybrid contraction and can use lists, tuples, and `super()`.
The compiled algebra methods use the supported Python subset listed at the end of this guide.
We can now use the completed class with the propagation interfaces.

## Run the backend

Append the following code to `custom_majorana.py`.
Ordinary Python source files let the compiler inspect the method definitions.

```python
import numpy as np

from propaq import Circuit, Propagator, Rotation

observable = -Majorana(0b0011, n_units=2)
generator = Majorana(0b0101, n_units=2)
angle = 0.37
circuit = Circuit([Rotation(generator, angle)])
propagator = Propagator(basis=Majorana, n_threads=1)

evolved = propagator.propagate(observable, circuit)
assert isinstance(evolved, Expansion)

result = propagator.expectation_value(observable, circuit, initial_state=0)
np.testing.assert_allclose(result.expectation_value, np.cos(angle), atol=1e-12, rtol=0)
```

The observable is $-i\gamma_0\gamma_1$, whose Jordan-Wigner image is $Z_0$.
The generator is $i\gamma_0\gamma_2$.
The packed state `0` is the vacuum on both sites.
For this case, the expectation value is $\cos(\mathrm{angle})$.

A rotation uses $U=\exp(-i\theta G/2)$ for generator $G$ and angle $\theta$.
`conjugate` computes $U^\dagger B U$ for one monomial $B$.
The engine distributes this action over the observable.
It routes contributions between partitions, merges equal keys, and applies configured truncation.
Circuits list gates in forward order, and propagation applies them in reverse order.
A flat gate list creates one layer per gate.

Integer keys require keyword-only `n_units`.
A sized `BitMask` can supply the system size, including leading zeros.
Terms are immutable, and `with_bits` constructs another term in the same space.
The operator layout must be a positive constant number of bits per unit.
The backend supports at most 4096 bits per term.

## Inspect compilation

No Rust implementation or Rust toolchain is needed to add this basis.
The class methods pass through the same xDSL and LLVM path as built-in bases.

```python
algebra = Majorana.ir()
algebra.verify()

module = Majorana.compile()
assert Majorana.compile() is module

program = module.program(n_units=2)
assert program.action_address != 0
llvm_ir = program.module_ir
assert "define" in llvm_ir
```

`ir()` exposes the verified xDSL module without compiling machine code.
`compile()` returns a cached runtime adapter.
`program(n_units)` specializes the layout and compiles LLVM kernels for that size.
The first propagation requests this specialization automatically.
The native program owns its executable code for use by the Rust backend.

The `coefficient_dtype = "float64"` declaration states that this basis preserves real coefficients for Hermitian monomials.
Complex input coefficients automatically select complex storage unless the caller chooses a dtype explicitly.
Custom bases default to `complex128`.

The `clifford_frame = True` declaration permits the optional Clifford optimization.
The compiler verifies the required algebra and rotation form.
Request it with `Propagator(basis=Majorana, clifford_frame=True)` for a noiseless run without truncation.
The general propagation path handles configurations with noise or truncation.

## Symbolic circuits

Use the same class with symbolic rotation angles.

```python
from propaq import Parameter, SurrogatePropagator

symbolic_circuit = Circuit([Rotation(generator, Parameter(0))])
builder = SurrogatePropagator(basis=Majorana, n_threads=1)
model = builder.build(observable, symbolic_circuit, initial_state=0)
angles = np.array([0.0, 0.2, 0.7])
values = model.evaluate_batch(angles[:, None])
np.testing.assert_allclose(values, np.cos(angles), atol=1e-12, rtol=0)
```

Symbolic angles can affect scalar coefficients.
They cannot determine operator keys, integer values, comparisons, branches, or loop bounds.
The compiler checks these dependencies before building the model.
See [surrogate models](surrogate.md) for evaluation and persistence.

## Use the shared interfaces

Custom bases accept the existing noise, truncation, logging, and streaming interfaces.

- [Noise models](noise.md) describe damping and basis noise actions.
- [Truncation](truncation.md) describes weight and coefficient cutoffs.
- [Compiled policies](compiled-policies.md) describe custom noise factors and truncation predicates.
- [Logging](logging.md) describes `Logger` and run diagnostics.
- [Streaming](streaming.md) describes expansion files and lazy term readers.
- [Hybrid simulation](hybrid.md) describes contraction with a matrix product state.

`Expansion.save(path)`, `Majorana.load_terms(path)`, and `Majorana.stream_terms(path)` use the algebra identity stored in term files.
A copied class has its own compiler identity, so use the same class when reading its term files.

## Supported Python in basis methods

The following lists the constructs and operations supported by the basis compiler.
It applies to compiled algebra methods, their helper methods, and properties that they read.
Imports, class construction, tensor conversion, and simulation setup run in ordinary Python.
Unsupported syntax raises a compiler error that identifies the method and source line.

### Values and control flow

| Construct | Supported form and conditions |
| --- | --- |
| Numeric literals | `True`, `False`, signed 64-bit integers, real numbers, and complex numbers such as `1j` |
| Numeric constants | Numeric module globals and numeric class attributes accessed through a term, such as `self.dimension` |
| Local variables | Single-name assignment such as `count = self.bits.count()` and reassignment compatible with the existing type |
| Return values | Explicit `return value`, including early returns in branches and loops. Every reachable function path must return a value |
| Branches | `if`, `elif`, `else`, and `a if condition else b`. Conditions must be boolean |
| Boolean operators | Short-circuit `and`, `or`, and boolean `not` |
| Range loops | `for index in range(stop)` or `range(start, stop)`, with an implicit step of one |
| Submask loops | `for subset in mask.subsets()`, including the zero submask |
| Loop state | Initialize accumulators before the loop. Loop variables must not shadow names in the enclosing scope |
| Helper calls | Ordinary instance methods on a term, including private helpers, with positional arguments and consistent argument types |
| Properties | Read-only property calculations on a term, with the same supported syntax |
| Documentation | Function docstrings and comments do not produce backend operations |

Methods cannot use variadic or keyword-only arguments in the compiled call interface.
Type annotations describe the Python API and do not add conversion operations.
Local variables need compatible types across branches.
Use `if mask.any()` to test a mask.

### Scalar operations

| Operation | Supported form and conditions |
| --- | --- |
| Arithmetic | `+`, `-`, `*`, `/`, and unary `-` on compatible scalars |
| Integer arithmetic | `//` and `%` on signed integers |
| Integer bit operations | `&`, <code>&#124;</code>, `^`, `~`, `<<`, and `>>`. Scalar shift counts must be from 0 through 63 |
| Powers | `value ** exponent`, where the exponent is an integer. The result has complex scalar type |
| Equality | `==` and `!=` on scalars, masks, or terms of compatible types |
| Ordering | `<`, `<=`, `>`, and `>=` on real or integer scalars |
| Real functions | Direct calls to `sin(value)`, `cos(value)`, and `sqrt(value)`, imported under those names from `propaq.math` |
| Complex components | `value.real`, `value.imag`, and `value.conjugate()` on complex scalars |

Scalar integers use signed 64-bit storage, rather than Python arbitrary-precision integers.
Keep intermediate integer values within that range.
Real arithmetic uses double precision, and complex arithmetic uses two double-precision components.
The compiler does not implicitly discard imaginary components or narrow a real number to an integer.

### Terms, expansions, and masks

| Operation | Supported form and conditions |
| --- | --- |
| Term fields | `term.bits`, `term.n_units`, and `term.n_bits` |
| New term key | `term.with_bits(mask)`, where `mask` has the required logical width |
| Expansion sums | Add or subtract terms and expansions, or negate them |
| Scalar coefficients | `scalar * term`, `term * scalar`, and scalar multiplication of expansions |
| Zero expansion | Return `0` or start an accumulator with `0 * self` |
| Operator products | `left.product(right)` for terms and expansions |
| Adjoint | `value.adjoint()` for terms and expansions |
| Mask construction | `BitMask(value, n_bits=width)` from a nonnegative integer and an explicit logical width |
| Mask fields | `mask.n_bits` and `mask.bits`, where `mask.bits` is the mask itself |
| Mask bit operations | `mask & other`, <code>mask &#124; other</code>, `mask ^ other`, and `~mask`. The right operand can also be an integer |
| Mask shifts | `mask << count` and `mask >> count` for nonnegative integer counts, preserving logical width |
| Mask indexing | `mask[index]` returns a scalar bit |
| Mask slices | `mask[start:stop:step]`, with a positive constant step. Omitted bounds and step use Python defaults |
| Bit count | `mask.count()` |
| Nonzero test | `mask.any()` |
| Prefix parity | `mask.prefix_parity()`, where result bit `i` is the parity of input bits below `i` |
| Interleaving | `left.interleave(right)` puts equal-width masks in the even and odd output positions |
| Small integer conversion | `mask.to_int()` requires the value to fit in a nonnegative signed 64-bit integer |

Equal-width masks are required for mask-to-mask bit operations.
Complements affect only logical bits, and slices pack selected bits into a sized mask.
Use `.product()` for operator multiplication. The `*` operator supplies scalar coefficients.
A nonzero scalar alone is not an operator expansion.

### Boundaries of the basis DSL

The compiled subset excludes lists, tuples, dictionaries, comprehensions, and generators.
It also excludes `while`, `break`, `continue`, loop `else`, `try`, `raise`, `assert`, and `with`.
Augmented assignment, annotated local assignment, tuple unpacking, recursion, and nested function definitions are not supported.
Term attributes cannot be mutated.
Comparisons cannot be chained, and membership tests are not supported.

Arbitrary Python functions, callbacks, NumPy calls, and object construction are not compiled.
Built-ins such as `len`, `sum`, `abs`, `int`, `float`, `complex`, and `print` are outside this basis-method whitelist.
The supported call forms are the scalar functions, mask constructor, mask methods, operator methods, and term helpers listed above.
