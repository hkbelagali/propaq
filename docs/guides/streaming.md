# Streaming and I/O

propaq is designed for large-scale HPC use, which can produce large observables that might benefit from disk storage for downstream processing. For this reason, we provide mechanisms for saving, loading, and streaming observables in a compressed gzip format. This also allows for distributed computing, i.e. dividing an observable across multiple nodes, processing each piece independently, and streaming the results into an analysis pipeline for later aggregation.

## Saving

The generic and named propagation interfaces accept `filename=`.
The generic interface returns an `Expansion`.
Named Pauli and Majorana interfaces return their named term sum types.

```python
from pathlib import Path
import tempfile
from propaq import Circuit, Pauli, Propagator, Rotation

workspace = tempfile.TemporaryDirectory()
path = Path(workspace.name) / "terms.gz"
observable = Pauli(2, n_units=1)
circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.3)])
prop = Propagator(basis=Pauli, n_threads=1)
propagated = prop.propagate(observable, circuit, filename=str(path))
```

An existing expansion or named term sum also supports `save`.
Files preserve the algebra identity, system size, and supported coefficients.

## Loading eagerly

Use the same basis class to load a generic expansion.
A named term sum uses its `from_file` method.

```python
reloaded = Pauli.load_terms(path)
assert reloaded.terms == propagated.terms
```

## Streaming lazily

The basis `stream_terms` method yields `(term, coefficient)` pairs.
A lazy reader avoids loading the entire file for a streaming reduction.
This resembles Python's built-in generator pattern.

```python
streamed_norm = sum(abs(coefficient) ** 2 for _, coefficient in Pauli.stream_terms(path))
assert abs(streamed_norm - sum(abs(c) ** 2 for c in propagated.terms.values())) < 1e-12
```

The named readers are `PauliTermStreamer` and `MajoranaTermStreamer`.
Their `from_file` methods read files from the corresponding named term sum interface.

## Merging from a stream

The `merge_from_file` allows for incremental merging of terms from disk into an eager term sum.
This supports the abovementioned aggregation pattern, where multiple independent streams can be merged into a single term sum.

```python
from propaq import PauliCircuit, PauliPropagator, PauliTermStreamer, PauliTermSum
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

qc = QuantumCircuit(1)
qc.rx(0.3, 0)
named_circuit = PauliCircuit.from_qiskit(qc)
named_observable = PauliTermSum.from_sparse_pauli_op(SparsePauliOp("Z"))
named_path = Path(workspace.name) / "named.gz"
named = PauliPropagator(n_threads=1).propagate(named_observable, named_circuit, filename=str(named_path))
accumulator = PauliTermSum()
accumulator.merge_from_file(PauliTermStreamer.from_file(str(named_path)))
assert dict(accumulator.items()) == dict(named.items())
workspace.cleanup()
```


## Worked examples

- [Term streaming](../examples/usage/06_term_streaming.ipynb)
- [Complex custom-basis files](../examples/usage/11_custom_basis_qudit_weyl.ipynb)
