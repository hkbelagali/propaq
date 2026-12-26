# Core concepts

## The Heisenberg picture

For a circuit unitary $C$, observable $O$, and initial density matrix $\rho_0$, the expectation is

$$
\langle O\rangle=\operatorname{Tr}(O C\rho_0 C^\dagger)
=\operatorname{Tr}(C^\dagger O C\rho_0).
$$

State propagation evolves $\rho_0$ forward.
Heisenberg propagation evolves $O$ backward to $\Theta=C^\dagger O C$.
Propaq then contracts the resulting operator with a reference state.
The computational reference-state argument is a packed integer.
An MPS can supply a more general state through [hybrid contraction](../guides/hybrid.md).

## Terms, term sums and branching

An operator is represented by basis terms $B_i$ and coefficients $c_i$.

$$
\Theta=\sum_i c_i B_i,\qquad c_i\in\mathbb{C}.
$$

Hermitian Pauli and Majorana expansions can use real coefficients.
Other bases and non-Hermitian observables can require complex coefficients.
Use `Basis` terms with `Expansion` for the generic interface.
`PauliString` and `PauliTermSum`, or `MajoranaMonomial` and `MajoranaTermSum`, provide named interfaces.

The built-in bases include Pauli, Majorana, Dirac, and qudit Weyl strings.
Select the Weyl local dimension with `Weyl.for_dimension(d)`.
A custom basis uses the same `Circuit`, `Rotation`, `Expansion`, and `Propagator` objects.
It does not require a custom term-sum class.

For Pauli strings $P$ and $B$ with $P^2=I$, define $R_P(\theta)=\exp(-i\theta P/2)$.
Commuting $P$ and $B$ leave $B$ unchanged.
For anticommuting strings,

$$
R_P(\theta)^\dagger B R_P(\theta)=\cos(\theta)B+i\sin(\theta)PB.
$$

This action can split one term into two contributions.
Other bases supply their own conjugation actions and can emit more terms.
A Clifford action in a Pauli representation maps a basis term to one basis term.
General circuits can produce exponential operator growth, although not every circuit does.

Merging adds coefficients for equal keys without approximation.
Truncation discards terms by selected rules and changes the calculation.
Its error depends on the circuit, observable, basis, and reference state.
See [truncation](../guides/truncation.md).

## Pauli versus Majorana

Pauli and Hermitian Majorana strings are related by the Jordan-Wigner map.
The representation and gate decomposition affect intermediate operator growth and runtime.
Neither basis is universally more efficient.

| Quantity | Pauli | Majorana |
| --- | --- | --- |
| Generic unit | One qubit | One fermionic site with two Majorana modes |
| Named circuit size | Qubits | `n_modes` counts Majorana modes |
| Named propagator | `PauliPropagator` | `MajoranaPropagator` |
| Typical operators | Spin strings | Fermionic monomials |

[Notebook 02](../examples/usage/02_pauli_vs_majorana.ipynb) compares the same fermionic ansatz in both representations.
Dirac strings provide creation, annihilation, and density factors directly.
Their weight convention differs from Pauli weight.
Check the basis contract before selecting a cutoff.

## Noise

Factor noise scales coefficients. `UniformNoiseModel` uses an exponential of the basis weight.
`DepolarizingNoise` supplies an explicit local Pauli channel.

Noise can change operator growth as well as physical predictions.
It is not a substitute for an accuracy-controlled truncation study.
See [noise models](../guides/noise.md).

## Surrogate propagation

A supported symbolic action keeps operator keys and branch structure independent of its angle values.
It records scalar coefficients in a reusable tape.
The native model evaluates that tape for different angle assignments without repeating circuit propagation.

Build cost and evaluation cost depend on the workload.
Use batch evaluation for multiple parameter vectors, and measure whether the build cost is recovered.
Complex surrogate methods retain imaginary expectations for non-Hermitian observables.
See [surrogate propagation](../guides/surrogate.md).

## The object model at a glance

See [Architecture and object model](architecture.md) for frontend objects, compilation, partitions, and outboxes.
