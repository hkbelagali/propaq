# Surrogate propagation

A surrogate build propagates an observable with symbolic angle slots. This allows users to 
perform a single, symbolic propagation and then evaluate it for many parameter assignments.
We demonstrate this with a simple Pauli rotation example.

## Building a model

```python
import numpy as np
from propaq import Circuit, Parameter, Pauli, SurrogatePropagator, Rotation

observable = Pauli(2, n_units=1)
circuit = Circuit([Rotation(Pauli(1, n_units=1), Parameter(0))])
builder = SurrogatePropagator(basis=Pauli, n_threads=1)
model = builder.build(observable, circuit, initial_state=0)
np.testing.assert_allclose(
    model.evaluate([0.4]), 
    np.cos(0.4), 
    atol=1e-12, 
    rtol=0
    )
print(model.n_terms, model.n_nodes, model.n_monomials)
```

`n_terms` counts terms that contribute to the compiled expectation.
`n_nodes` counts scalar instructions in the tape.
`n_monomials` is an upper-bound diagnostic for scalar monomials.

## Batch and complex evaluation

Each row passed to `evaluate_batch` supplies one value for every angle slot.
Rows are evaluated in parallel and results retain row order.

```python
parameter_sets = [[0.1], [0.4], [0.8]]
values = model.evaluate_batch(parameter_sets)
np.testing.assert_allclose(
    values, 
    np.cos(np.asarray(parameter_sets)[:, 0]), 
    atol=1e-12,
    rtol=0
    )
```

Use `evaluate_complex` and `evaluate_complex_batch` for a non-Hermitian observable with a complex expectation.
The real methods reject a non-negligible imaginary result.

## Framework parameters and variational models

`Circuit.from_qiskit` and `Circuit.from_cirq` accept `symbolic=True` for supported adapters.
A framework parameter can map to several angle slots.
Use `circuit.parameter_values(binding)` for model evaluation or `circuit.bind(binding)` for numerical propagation.
The adapters retain supported affine factors and fixed angle offsets.

```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter as QiskitParameter
from qiskit.quantum_info import SparsePauliOp, Statevector

parameter = QiskitParameter("theta")
qc = QuantumCircuit(1)
qc.rx(2 * parameter + 0.1, 0)
qc.ry(parameter, 0)
framework_circuit = Circuit.from_qiskit(qc, basis=Pauli, symbolic=True)
framework_model = builder.build(observable, framework_circuit)
binding = {parameter: 0.3}
value = framework_model.evaluate(framework_circuit.parameter_values(binding))
expected = Statevector.from_instruction(qc.assign_parameters(binding)).expectation_value(SparsePauliOp("Z")).real
np.testing.assert_allclose(
    value, 
    expected, 
    atol=1e-12, 
    rtol=0
    )
```

`VariationalSurrogateModel` combines the native model with recorded Qiskit parameter sources.
It accepts a parameter mapping or a sequence in its `parameters` order.
The named surrogate circuit and propagator interfaces use the same runtime.

```python
from propaq import VariationalSurrogateModel

variational = VariationalSurrogateModel(
    framework_model,
    framework_circuit.parameter_sources,
    framework_circuit.qiskit_parameters,
)
np.testing.assert_allclose(
    variational.evaluate(binding), 
    expected, 
    atol=1e-12, 
    rtol=0
    )
```

## Truncation in the surrogate

Surrogate builds support weight limits, conservative coefficient bounds, live-term thresholds, and symbolic policies.
`CompiledTruncator` definitions apply only to numerical propagation.
A numerical custom predicate cannot be passed to a symbolic build.

| Policy | Meaning |
| --- | --- |
| `WeightTruncator` | Limits the selected basis weight |
| `CoefficientTruncator` | Uses a conservative bound on the complete symbolic coefficient |
| `TermBudget` | Disables lossy pruning below a live-term threshold |
| `FrequencyTruncator` | Limits the grade of parameter-dependent scalar factors |
| `Simplify` | Shares equivalent scalar subexpressions without changing the expression |

```python
from propaq import CoefficientTruncator, FrequencyTruncator, Simplify

bounded_builder = SurrogatePropagator(
    basis=Pauli,
    truncation=[Simplify(), FrequencyTruncator(4), CoefficientTruncator(1e-10)],
    n_threads=1,
)
bounded = bounded_builder.build(observable, circuit)
np.testing.assert_allclose(
    bounded.evaluate_batch(parameter_sets), 
    values, 
    atol=1e-12, 
    rtol=0
    )
```

## Persistence

The surrogate propagation gives a compact representation of the symbolic backpropagated observable, which can be saved to disk. This allows for later reuse without repeating the expensive circuit propagation.

```python
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "model.gz"
    model.save(str(path))
    loaded = builder.load(path)
    np.testing.assert_allclose(
        loaded.evaluate_batch(parameter_sets), 
        values, 
        atol=1e-14, 
        rtol=0
        )
```

`PauliSurrogateModel` and `MajoranaSurrogateModel` are names for the same native model class.
The named propagators select the basis during construction.

## Worked examples

- [Variational optimization](../examples/usage/04_variational_surrogate.ipynb)
- [Persistence and batch evaluation](../examples/usage/05_surrogate_persistence.ipynb)
- [Custom Weyl surrogate](../examples/usage/11_custom_basis_qudit_weyl.ipynb)
