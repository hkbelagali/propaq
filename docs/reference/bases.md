# Bases

A basis defines the bit layout and the algebra of an operator family. Propaq
includes the four bases listed below. Subclass
[`Basis`][propaq.basis.Basis] to define another basis.

The top-level `propaq` package exports every class on this page.

See the guide to [define a basis](../guides/custom-basis.md).

`Weyl` requires an explicit local dimension. Use `Qudit = Weyl.for_dimension(5)`
for five-level sites. The same dimension applies to all sites in a basis class.
Even, odd, and composite dimensions of at least two are supported.
The operator key stores a shift exponent and a clock exponent per site.
Each exponent and reference-state digit uses `(d-1).bit_length()` bits for dimension `d`.
Unused reference-state digits are rejected before numerical and surrogate evaluation.

```python
from propaq import Circuit, Propagator, Rotation, Weyl

Qudit = Weyl.for_dimension(5)
shift = Qudit(1, n_units=1)
clock = Qudit(1 << Qudit.digit_bits, n_units=1)
observable = 0.5 * (clock + clock.adjoint())
propagator = Propagator(basis=Qudit, n_threads=1)
value = propagator.expectation_value(observable, Circuit([Rotation(shift, 0.4)]))
```

For a Weyl string `W` with complex phase `p`, the Hermitian generator is
`(p*W + p.conjugate()*W.adjoint())/2`. The rotation is `exp(-i*angle*G/2)`
for that generator `G`. Each local Weyl matrix raised to power `d` is the identity.
The gate action uses a finite Fourier sum with `d` powers of the generator.
Larger dimensions increase the scalar work and can increase the number of emitted terms.
The backend supports at most 4096 operator bits per term.
Hybrid MPS contraction supports local dimensions from 2 through 16.


## Basis interface

::: propaq.basis
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - Basis
        - Expansion

::: propaq.bits.BitMask
    options:
      heading_level: 3

## Built-in bases

::: propaq.bases
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - Pauli
        - Majorana
        - Dirac
        - Weyl

## Scalar functions

The module `propaq.math` exports `sin`, `cos`, `exp`, and `sqrt` from the
standard `math` module. Use these functions in basis methods and policy
methods. The compiler lowers calls to them to native code.
