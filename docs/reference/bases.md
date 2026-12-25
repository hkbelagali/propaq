# Bases

A basis defines the bit layout and the algebra of an operator family. Propaq
includes the Pauli, Majorana, and Dirac bases. Subclass
[`Basis`][propaq.basis.Basis] to define another basis.

The top-level `propaq` package exports every class on this page.

See the guide to [define a basis](../guides/custom-basis.md).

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

## Scalar functions

The module `propaq.math` exports `sin`, `cos`, `exp`, and `sqrt` from the
standard `math` module. Use these functions in basis methods and policy
methods. The compiler lowers calls to them to native code.
