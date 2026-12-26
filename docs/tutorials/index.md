# Tutorials

Explanations and runnable examples are grouped by topic. Start with the
[quickstart](../getting-started/quickstart.md), then follow the topics you need.

## Propagation
- [First calculation](../examples/usage/01_getting_started.ipynb) runs an observable through a circuit.
- [Circuits and gates](../guides/circuits.md) explains circuit conversion and gate registration.
- [Pauli and Majorana](../examples/usage/02_pauli_vs_majorana.ipynb) compares the two bases.
- [Custom gate registration](../examples/usage/09_custom_gate_registration.ipynb) adds a gate decomposition.

## Truncation and noise

- [Truncation](../guides/truncation.md) explains coefficient and weight cutoffs, plus the live-term activation threshold.
- [Truncation in practice](../examples/usage/03_truncation_pipelines.ipynb) compares policies with an untruncated calculation.
- [Noise models](../guides/noise.md) applies noise during propagation.
- [Compiled policies](../guides/compiled-policies.md) defines custom noise factors and truncation predicates.
- [Noise policy source](https://github.com/hkbelagali/propaq/blob/main/examples/truncation_and_noise/01_noise_models.py) and
  [truncation policy source](https://github.com/hkbelagali/propaq/blob/main/examples/truncation_and_noise/02_truncation_models.py)
  provide complete Python examples.

## Parameterized circuits

- [Surrogate models](../guides/surrogate.md) explains symbolic propagation and model evaluation.
- [Variational example](../examples/usage/04_variational_surrogate.ipynb) evaluates parameter assignments.
- [Saving a model](../examples/usage/05_surrogate_persistence.ipynb) saves, loads, and inspects a surrogate.

## Extrapolation

- [What is extrapolation?](../guides/extrapolation.md) explains cutoff and noise sweeps.
- [Zero cutoff extrapolation](../examples/usage/07_zero_cutoff_extrapolation.ipynb) estimates a result without coefficient truncation.
- [Zero noise extrapolation](../examples/usage/08_zero_noise_extrapolation.ipynb) estimates a noiseless result.

## Working with results

- [Streaming and I/O](../guides/streaming.md) explains the term-file format and lazy readers.
- [Streaming example](../examples/usage/06_term_streaming.ipynb) processes saved observables.
- [Logging and profiling](../guides/logging.md) explains the run diagnostics.

## Other bases and states

- [Define a basis](../guides/custom-basis.md) implements the operator algebra in Python.
- [Qudit example](../examples/usage/11_custom_basis_qudit_weyl.ipynb) propagates a custom Weyl basis.
- [Hybrid simulation](../guides/hybrid.md) combines Schrodinger and Heisenberg evolution.
- [Hybrid example](../examples/usage/10_hybrid_schrodinger_heisenberg.ipynb) contracts an observable with an MPS.
- [Mean-field quantum fluid dynamics](quantum-fluid.ipynb) runs the lattice model and explains its Propaq implementation.

