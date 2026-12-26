# Hybrid Schrodinger-Heisenberg simulation
propaq supports hybrid Schrodinger-Heisenberg simulation, where part of the circuit is simulated as an MPS, and the other half is 
simulated via Heisenberg propagation. The expectation values are then evaluated as overlaps across the circuit partition.
We split a circuit into an early state-preparation part $C_2$ and a later operator-propagation part $C_1$.
The full unitary is $C=C_1C_2$.

$$
\langle\psi_0|C^\dagger O C|\psi_0\rangle
=\langle\psi|C_1^\dagger O C_1|\psi\rangle,
\qquad |\psi\rangle=C_2|\psi_0\rangle.
$$


We need to install the hybrid backend for propaq, which includes `quimb`.
```sh
pip install 'propaq[hybrid]'
```

## Check a small circuit split

Qiskit `early.compose(tail)` appends the tail in execution order.
Its matrix unitary is $C_1C_2$ in the equation above.

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from propaq import PauliCircuit, PauliPropagator, PauliTermSum, hybrid_expectation_value

early = QuantumCircuit(4)
early.h(0)
early.cx(0, 1)
early.ry(0.3, 2)
tail = QuantumCircuit(4)
tail.rzz(0.2, 1, 2)
tail.rx(0.4, 1)
observable = SparsePauliOp.from_list([("IIZZ", 0.6), ("IIXX", 0.4)])
terms = PauliTermSum.from_sparse_pauli_op(observable)
prop = PauliPropagator(n_threads=1, pin_threads=False)
evolved = prop.propagate(terms, PauliCircuit.from_qiskit(tail))
value = hybrid_expectation_value(evolved, early, initial_state=0)
expected = Statevector.from_instruction(early.compose(tail)).expectation_value(observable).real
np.testing.assert_allclose(value, expected, atol=1e-10, rtol=0)
```

## Supply an MPS directly

The state argument can be an existing quimb `MatrixProductState`.
This permits explicit control of bond dimension and compression.
When an MPS is supplied, it already includes state preparation and the integer `initial_state` is not used.

```python
import qiskit.qasm2 as qasm2
import quimb.tensor as qtn

state = qtn.CircuitMPS.from_openqasm2_str(qasm2.dumps(early)).psi
np.testing.assert_allclose(hybrid_expectation_value(evolved, state), expected, atol=1e-10, rtol=0)
```

MPS compression and operator truncation are separate approximations.
Increase their accuracy independently and compare small cases with a dense reference.
The operator cost is set by the chosen tail, while MPS cost depends on the state entanglement and bond dimensions.
A shallow tail does not make an arbitrary early circuit inexpensive.

## Other local spaces

A generic `Expansion` can be contracted with an MPS when its basis supplies the required tensor representation.
Define `local_dim`, `local_matrix`, and any needed `tensor_product` phase convention.

## Worked examples

- [Hybrid circuit simulation](../examples/usage/10_hybrid_schrodinger_heisenberg.ipynb)
- [Qudit MPS contraction](../examples/usage/11_custom_basis_qudit_weyl.ipynb)
