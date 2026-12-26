# Circuits and gates

A generic `Circuit` contains layers of `Rotation` objects. Each rotation has
a basis generator and an angle. Use `Expansion` for a sum of observable terms.
Built-in and user-defined bases use these same interfaces.

```python
import numpy as np
from propaq import Circuit, Expansion, Pauli, Propagator, Rotation

x = Pauli(1, n_units=1)
z = Pauli(2, n_units=1)
circuit = Circuit([Rotation(x, 0.4)])
observable = Expansion({z: 1.0})
value = Propagator(basis=Pauli).expectation_value(observable, circuit).expectation_value
np.testing.assert_allclose(value, np.cos(0.4), atol=1e-12)
```

A flat rotation list places each rotation in a separate layer. Nested lists
specify layers explicitly. This distinction affects layer noise.
An empty circuit has no noise applications. `Circuit([[]])` has one empty
layer and applies its configured channel once.

## Framework conversion

Qiskit and optional Cirq adapters lower supported gates to rotations.
The generic API selects a basis explicitly.

```python
from qiskit import QuantumCircuit
from propaq import Majorana, MajoranaCircuit, PauliCircuit

qc = QuantumCircuit(2)
qc.ry(0.3, 0)
qc.cx(0, 1)
generic = Circuit.from_qiskit(qc, basis=Pauli)
pc = PauliCircuit.from_qiskit(qc)
mc = MajoranaCircuit.from_qiskit(qc, n_modes=2 * qc.num_qubits)
majorana_generic = Circuit.from_qiskit(qc, basis=Majorana)
```

The named Majorana frontend counts Majorana modes. There are two such modes
per qubit. The generic Majorana API uses `n_units` for sites, with two
Majorana generators per site.

Install `propaq[cirq]` for Cirq conversion. Install `propaq[ffsim]` for the
`MajoranaCircuit.from_ffsim_*` constructors. These include orbital rotations,
diagonal Coulomb evolution, UCJ, and UCCSD inputs. OpenFermion integration
converts fermionic observables with `MajoranaTermSum.from_openfermion`.
It does not provide a circuit constructor.

## The native gate basis

The Qiskit adapter directly handles `xx_plus_yy`, `p`, `rz`, `rx`, `ry`,
`cp`, `x`, `swap`, `rxx`, `ryy`, `rzz`, and `rzx`.
The Cirq adapter handles its supported power gates, including single-Pauli,
Pauli-pair, controlled-phase, swap, and iSWAP families.
A basis with its own `lower_qiskit_gate` or `lower_cirq_gate` hook can provide
custom gate lowering.

## The transpile fallback

For supported non-native gates, conversion uses Qiskit transpilation or Cirq
decomposition. Unsupported instructions can raise an error. Extra rotations
can increase propagation work. `GateDecompositionWarning` reports fallback
conversion when the warning filter permits it.

## Registering a custom gate

`register_qiskit_gate` and `register_cirq_gate` install generator
decompositions for non-native gates. This CNOT decomposition works with the
Pauli and Majorana adapters.

```python
import math

from propaq.circuits import pauli_rotation_generator, register_qiskit_gate


def cnot_terms(instr_or_op, q_indices, width, rep):
    i, j = q_indices  # control, target
    n_qubits = rep.qubits_in_width(width)

    def label(axis_i, axis_j):
        chars = ["I"] * n_qubits
        if axis_i:
            chars[n_qubits - 1 - i] = axis_i
        if axis_j:
            chars[n_qubits - 1 - j] = axis_j
        return "".join(chars)

    terms = []
    for axis_i, axis_j, coeff in (
        ("Z", None, math.pi / 2),
        (None, "X", math.pi / 2),
        ("Z", "X", -math.pi / 2),
    ):
        gen, unit = pauli_rotation_generator(rep, label(axis_i, axis_j))
        terms.append((gen, coeff * unit))
    return [terms]


register_qiskit_gate("cx", cnot_terms)
```


The callback receives the instruction, site indices, representation width,
and representation adapter. It returns a nested list of generator-angle pairs.
Use `rep.qubits_in_width(width)` to obtain the qubit count. The Majorana
representation width is a mode count. Qiskit labels place qubit zero at the
rightmost character. Keep the callback valid for every supplied width and
site index.

The default `validate=True` checks the first use for each representation.
The registry caches that validation. It does not prove a parameterized
formula for all parameter values. Re-registering clears the corresponding
validation cache. A failed check raises `GateValidationError`.
Cirq registration matches the exact gate type, not its subclasses.
Registrations belong to the current Python process.

## Parameterized circuits

Convert symbolic Qiskit angles to a generic surrogate circuit.

```python
from qiskit.circuit import Parameter
from propaq import SurrogatePropagator

theta = Parameter("theta")
parameterized_qc = QuantumCircuit(1)
parameterized_qc.rx(2 * theta + 0.1, 0)
sc = Circuit.from_qiskit(parameterized_qc, basis=Pauli, symbolic=True)
model = SurrogatePropagator(basis=Pauli).build(observable, sc)
values = sc.parameter_values({theta: 0.2})
np.testing.assert_allclose(model.evaluate(values), np.cos(0.5), atol=1e-12)
```

The adapter maps source parameters to its angle slots. Use `parameter_values`
or `bind` for this mapping. See the [surrogate guide](surrogate.md).

## Worked examples

- [First calculation](../examples/usage/01_getting_started.ipynb)
- [Custom gate registration](../examples/usage/09_custom_gate_registration.ipynb)
