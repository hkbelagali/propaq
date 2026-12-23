# propaq
[![Docs](https://img.shields.io/badge/docs-hkbelagali.github.io/propaq-blue)](https://hkbelagali.github.io/propaq)
[![CI](https://github.com/hkbelagali/propaq/actions/workflows/workflow.yml/badge.svg)](https://github.com/hkbelagali/propaq/actions/workflows/workflow.yml)
[![PyPI](https://img.shields.io/pypi/v/propaq)](https://pypi.org/project/propaq/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![arXiv](https://img.shields.io/badge/arXiv-2609.07730-b31b1b.svg)](https://arxiv.org/abs/2609.07730)

Fast Heisenberg-picture propagation for quantum many-body simulation.

## Gallery

Propaq supports Heisenberg propagation in user-defined bases, including Pauli, Majorana, Dirac, Weyl, and Fock-dyad bases.  Additionally, users can define suitable bases for Lindbladian evolution.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/pauli_ising.svg"><img src="docs/assets/gallery/pauli_ising.png" alt="Kicked Ising magnetization" width="100%"></a>
      <br>
      <sub>Kicked Ising chain - Pauli basis</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/majorana_transport.svg"><img src="docs/assets/gallery/majorana_transport.png" alt="Fermionic site operator transport" width="100%"></a>
      <br>
      <sub>Quadratic fermion chain - Majorana basis</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/dirac_interference.svg"><img src="docs/assets/gallery/dirac_interference.png" alt="Interacting fermion density imbalance" width="100%"></a>
      <br>
      <sub>Interacting fermion chain - Dirac basis</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/weyl_clock.svg"><img src="docs/assets/gallery/weyl_clock.png" alt="Coupled qutrit clock order" width="100%"></a>
      <br>
      <sub>Coupled qutrits - Weyl basis</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/spin_one_dynamics.svg"><img src="docs/assets/gallery/spin_one_dynamics.png" alt="Spin-one population dynamics" width="100%"></a>
      <br>
      <sub>Spin-1 dynamics - matrix-unit basis</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/fock_kerr_revivals.svg"><img src="docs/assets/gallery/fock_kerr_revivals.png" alt="Four-level Kerr oscillator revivals" width="100%"></a>
      <br>
      <sub>Four-level Kerr oscillator - Fock-dyad basis</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/lindblad_pauli.svg"><img src="docs/assets/gallery/lindblad_pauli.png" alt="Driven qubit with Lindblad amplitude damping" width="100%"></a>
      <br>
      <sub>Decaying driven qubit - Pauli basis</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/assets/gallery/lindblad_majorana.svg"><img src="docs/assets/gallery/lindblad_majorana.png" alt="Lindbladian fermion transport with particle loss" width="100%"></a>
      <br>
      <sub>Lossy fermion dimer - Majorana basis</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <a href="docs/assets/gallery/lindblad_dirac.svg"><img src="docs/assets/gallery/lindblad_dirac.png" alt="Interacting fermion pair with Lindblad particle loss" width="50%"></a>
      <br>
      <sub>Lossy interacting pair - Dirac basis</sub>
    </td>
  </tr>
</table>


## Features

Propaq has one compiled engine for all operator bases. A basis defines its bit layout, product, adjoint, weight, overlap, and gate action in Python. Propaq lowers these methods through xDSL to LLVM and runs them on a parallel Rust backend. You do not need a Rust toolchain to add a basis.

- Custom operator bases: `Propagator` accepts every subclass of `Basis`. The package includes the `Pauli`, `Majorana`, and `Dirac` bases. You can add other bases, such as a qudit Weyl basis.
- Conversions:  `Circuit` and `Rotation` describe gates in any basis. Currently, support for parsing `Qiskit` and `Cirq` circuits is available. Further conversions can be added by subclassing `Circuit`.
- Built-in models include uniform damping for any basis and local qubit depolarization for the Pauli basis. Through the compiled basis interface, custom noise can be added.
- Truncation models are also supported for any basis and can be combined with noise. Truncation models can be composed with each other.
- Compiled policies: Noise factors and truncation predicates written in Python compile to native code through the same path as a basis.
- Surrogate models: `SurrogatePropagator` compiles a parameterized circuit into a model that you can evaluate many times. The models support variational algorithms.
- Hybrid Schrodinger-Heisenberg simulation contracts a propagated observable with a matrix product state. The basis must supply local matrices.
- Extrapolators estimate expectation values in the limit of zero noise or zero truncation error.
- Propaq can save, load, and stream terms. It can also log each run and parse the logs for profiling.

Propaq implements the algorithms described in these papers. 

- M. S. Rudolph, T. Jones, Y. Teng, A. Angrisani, and Z. Holmes. [Pauli Propagation: A Computational Framework for Simulating Quantum Systems](https://arxiv.org/abs/2505.21606), 2025.
- A. Miller et al. [Simulation of Fermionic circuits using Majorana Propagation](https://arxiv.org/abs/2503.18939), 2025.

Propaq adopts several low-level design elements critical for performance from [monoprop](https://github.com/Algorithmiq/monoprop) ([Citation](https://github.com/Algorithmiq/monoprop/blob/main/CITATION.cff) and A. Miller et al., In preparation). These include BasisString, OperatorIndex, InvertedIndex, partitioning, thread assignment, and pinning, and are marked in relevant source files. These components were originally implemented for Pauli/Majorana propagation in monoprop, and have been generalized for arbitrary bases in propaq.

## Installation

```bash
pip install propaq
```

Requires Python 3.11+ and a pre-built wheel for your platform (Linux x86-64, macOS, Windows).

The core install includes `xdsl`, `llvmlite`, `numpy`, `scipy`, `qiskit`, and
`tqdm`. Users can also install optional dependencies for framework integration.

```bash
pip install "propaq[cirq,ffsim,openfermion,hybrid]"
```

| Extra | Enables |
| --- | --- |
| `cirq` | Building circuits from Cirq, and `register_cirq_gate` |
| `ffsim` | The `from_ffsim_*` circuit constructors and `MajoranaTermSum.from_ffsim` |
| `openfermion` | Converting OpenFermion fermionic operators into propaq observables |
| `hybrid` | `propaq.hybrid`. Hybrid Schrodinger-Heisenberg expectation values against a `quimb` MPS |

For development, install the Rust toolchain first. Then clone the repository
and install the package with the following command.

```bash
pip install -e ".[dev]"
```
This builds the Rust backend from source with `maturin`. You can also build the
backend with `maturin develop` or `maturin build`. Install the resulting wheel with
`pip install target/wheels/propaq-*.whl`.

 Install pre-commit hooks with
```bash
pre-commit install
```

## Quick start

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate, RZGate, SwapGate

from propaq import Pauli, PauliCircuit, PauliPropagator, UniformNoiseModel, WeightTruncator

# Build a random 4-qubit circuit
qc = QuantumCircuit(4)
qc.append(XXPlusYYGate(np.pi / 4, 0.0), [0, 1])
qc.append(RZGate(np.pi / 3), [2])
qc.append(SwapGate(), [2, 3])
qc.rx(0.2, 0)

observable = sum(Pauli(2 << (2 * site), n_units=4) for site in range(4))
circuit = PauliCircuit.from_qiskit(qc)
propagator = PauliPropagator(
    noise=UniformNoiseModel(damping=0.001),
    truncation=WeightTruncator(4),
)
result = propagator.expectation_value(observable, circuit, initial_state=0)
print("Expectation value:", result.expectation_value)
```

For a more detailed introduction, see the [documentation](https://hkbelagali.github.io/propaq).

- [Getting started](https://hkbelagali.github.io/propaq/getting-started/) - installation, quickstart, core concepts
- [Guides](https://hkbelagali.github.io/propaq/guides/) - truncation, noise, surrogate propagation, extrapolation, streaming
- [Examples](https://hkbelagali.github.io/propaq/examples/) - the notebooks under [`examples/`](examples)
- [API reference](https://hkbelagali.github.io/propaq/reference/)

### Building the docs locally

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Citation

If you use propaq in your research, cite the following work.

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
