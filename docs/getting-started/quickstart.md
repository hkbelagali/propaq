# Quickstart

We start with basic setup and a small propagation. We assume that you've installed propaq and NumPy 
through `pip install propaq numpy`

## 1. Build a circuit

We'll prepare the circuit with a single rotation around the X axis. 
$$
G = \exp(-i \theta X / 2)
$$

with \(\theta = 0.6\).
```python
import numpy as np
from propaq import PauliCircuit, PauliString, PauliPropagator, PauliRotation

angle = 0.6
x = PauliString(x=1, z=0, n_qubits=1)
circuit = PauliCircuit([PauliRotation(x, angle)])
```
We specify the Pauli string by its x and z bitmasks, and define the circuit in terms of generators.
## 2. Choose an observable and state

Here the observable is Y and the initial computational state is $|0\rangle$.
The packed initial-state integer is zero. 

```python
from propaq import PauliTermSum

observable = PauliTermSum({PauliString(x=1,z=1, n_qubits=1): 1.0})
prop = PauliPropagator(n_threads=4, pin_threads=False)
result = prop.expectation_value(observable, circuit, initial_state=0)
np.testing.assert_allclose(
    np.abs(result.expectation_value), 
    np.sin(angle), 
    atol=1e-12, 
    rtol=0
    )
print(result.expectation_value)
```

`expectation_value` returns a `PropagationResult` with the value and diagnostics.
Its `n_terms` field is a list of per-gate live-term counts.

## 3. Inspect the propagated operator

`propagate` returns an `Expansion` for the generic interface.
For the Pauli (and Majorana) bases, this is wrapped into a `PauliTermSum`.

```python
evolved = prop.propagate(observable, circuit)
print(type(evolved).__name__, len(evolved))
for term, coefficient in evolved.items():
    print(term, coefficient)
```

## 4. Add noise and truncation when needed

The following Pauli calculation uses an explicit local depolarizing channel.
Its probability applies once per circuit layer.
Weight and coefficient limits control operator growth.
Their effect must be checked against an untruncated reference.

```python
from propaq import CoefficientTruncator, DepolarizingNoise, WeightTruncator

noisy = PauliPropagator(
    noise=DepolarizingNoise(probability=0.01),
    truncation=[WeightTruncator(2), CoefficientTruncator(1e-8)],
    n_threads=1,
    pin_threads=False,
)
noisy_result = noisy.expectation_value(observable, circuit)
np.testing.assert_allclose(
    np.abs(noisy_result.expectation_value), 
    0.99 * np.sin(angle), 
    atol=1e-12, 
    rtol=0
    )
```

`TermBudget` can disable lossy pruning below a live-term threshold.
It does not guarantee a minimum term count after an active pruning pass.
See [truncation](../guides/truncation.md) and [noise](../guides/noise.md).

## 5. Convert a framework circuit

Qiskit is a core dependency. Cirq conversion requires the `cirq` extra.

```python
from qiskit import QuantumCircuit

qc = QuantumCircuit(1)
qc.rx(angle, 0)
converted = PauliCircuit.from_qiskit(qc)
converted_result = prop.expectation_value(observable, converted)
np.testing.assert_allclose(
    np.abs(converted_result.expectation_value), 
    np.sin(angle), 
    atol=1e-12, 
    rtol=0
    )
```

The named interfaces adapt their inputs to the same compiled runtime.
Choose either tab below. Both use `qc` and `angle` from the preceding cells.

=== "Pauli"

    ```python
    from qiskit.quantum_info import SparsePauliOp
    from propaq import PauliCircuit, PauliPropagator, PauliTermSum

    named_circuit = PauliCircuit.from_qiskit(qc)
    named_observable = PauliTermSum.from_sparse_pauli_op(SparsePauliOp("Z"))
    named_prop = PauliPropagator(n_threads=1, pin_threads=False)
    named_result = named_prop.expectation_value(named_observable, named_circuit)
    np.testing.assert_allclose(
        named_result.expectation_value, 
        np.cos(angle), 
        atol=1e-12, 
        rtol=0
        )
    ```

=== "Majorana"

    ```python
    from qiskit.quantum_info import SparsePauliOp
    from propaq import MajoranaCircuit, MajoranaPropagator, MajoranaTermSum

    named_circuit = MajoranaCircuit.from_qiskit(qc, n_modes=2 * qc.num_qubits)
    named_observable = MajoranaTermSum.from_sparse_pauli_op(SparsePauliOp("Z"))
    named_prop = MajoranaPropagator(n_threads=1, pin_threads=False)
    named_result = named_prop.expectation_value(named_observable, named_circuit)
    np.testing.assert_allclose(
        named_result.expectation_value, 
        np.cos(angle), 
        atol=1e-12, 
        rtol=0
        )
    ```

The named `propagate` methods return their named term sum types.
Both named and generic methods accept `filename=` to save the final operator.
The calculation still holds its working operator in memory.

## Where to go next

- [Core concepts](concepts.md) explains operator propagation and approximation.
- [Architecture](architecture.md) follows the compiler and Rust runtime.
- [Tutorials](../tutorials/index.md) lists all worked examples.
