---
title: propaq
hide:
  - navigation
  - toc
---

## Start with an observable

Compute expectation values by evolving an operator through a circuit.
Choose Pauli, Majorana, or a custom operator basis, then set the noise and
truncation rules for the calculation.

```python title="Back-propagate an observable through a fermionic circuit"
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate, RZGate, SwapGate
from qiskit.quantum_info import SparsePauliOp

from propaq.circuits import MajoranaCircuit
from propaq.datatypes import MajoranaTermSum
from propaq.noise import UniformNoiseModel
from propaq.propagators import MajoranaPropagator
from propaq.truncation import WeightTruncator, CoefficientTruncator, TermBudget

qc = QuantumCircuit(4)
qc.append(XXPlusYYGate(np.pi / 4, 0.0), [0, 1])
qc.append(RZGate(np.pi / 3), [2])
qc.append(SwapGate(), [2, 3])

observable = SparsePauliOp.from_list([("XIII", 1.0), ("IXII", 1.0)])

prop = MajoranaPropagator(
    noise=UniformNoiseModel(damping=0.001),
    truncation=[
        WeightTruncator(weight=10),
        CoefficientTruncator(coefficient=1e-5),
        TermBudget(min_terms=1_000_000),
    ],
)

result = prop.expectation_value(
    MajoranaTermSum.from_sparse_pauli_op(observable),
    MajoranaCircuit.from_qiskit(qc, n_modes=2 * qc.num_qubits),
    initial_state=0,
)
print(result.expectation_value)
```


## What you can do

- Propagate observables in the Pauli, Majorana, Dirac, Weyl or custom operator bases!
- Control approximations through in-built truncation strategies like weight/coefficient truncation,
or define your own using propaq's DSL.
- Conduct parameter sweeps for variational circuits and observables using the surrogate propagators
in any basis.
- Sweep truncation parameters to extrapolate ideal expectation values.
- Stream saved observables for post-processing and combine term files from separate jobs.
The propagation engine uses shared-memory workers on one machine.

Follow the [tutorials](tutorials/index.md) for explanations and runnable notebooks
on each topic. Use the [API reference](reference/index.md) for signatures and contracts.

To start off, consider exploring how the background for this website was generated! It models
mean-field quantum fluid dynamics using propaq [here](tutorials/quantum-fluid.ipynb).

## Install

```bash
pip install propaq
```

Python 3.11 or later is required. See [installation](getting-started/installation.md)
for optional dependencies and source builds.

## Citation
If you use propaq in your research, please cite the following work:
```bibtex
@misc{Propaq,
      title={Propaq: A Python package for Heisenberg Propagation},
      author={Hrishikesh Belagali and Ryan LaRose},
      year={2026},
      eprint={2609.07730},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2609.07730},
}
```
## References

- M. S. Rudolph, T. Jones, Y. Teng, A. Angrisani, and Z. Holmes.
  *Pauli Propagation. A Computational Framework for Simulating Quantum Systems.*
  [arXiv 2505.21606](https://arxiv.org/abs/2505.21606).
- A. Miller et al. *Simulation of Fermionic circuits using Majorana Propagation.*
  [arXiv 2503.18939](https://arxiv.org/abs/2503.18939).
