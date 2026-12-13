# Adaptive local Pauli frames

This example implements Algorithm 1 of
[Pauli propagation in adaptive local frames](https://arxiv.org/abs/2611.11647).
All added implementation, tests, build files, and results are in this directory.
The installed propaq extension and its source need no changes.

## Build and run

Use the repository's Python environment with propaq, xDSL, llvmlite, NumPy,
SciPy, pytest, and Rust 1.88 or later. The local loader currently supports Linux
x86-64. From the repository root, run

```sh
bash examples/papers/adaptive_frames/build_native.sh
python -m pytest examples/papers/adaptive_frames/tests.py -q
python -m examples.papers.adaptive_frames
```

The build script uses a portable x86-64 Rust target. This overrides the parent
repository's `target-cpu=native` setting for this example only. LLVM kernels
compile for the host CPU when the Python program starts.
The example loads its own shared library directly from `native/target/release`.
It does not install or replace the propaq extension.
The offline build requires cached Cargo dependencies. Remove `--offline` from
the build command if dependencies must first be downloaded.

## Use the compiled path

```python
from examples.papers.adaptive_frames.model import FrameExpansion, LocalRotation
from propaq import Pauli

state = FrameExpansion(Pauli(2, n_units=2))
gates = [LocalRotation((0, 1), generator=5, angle=0.3)]
state.propagate(gates, budget=16)
value = state.product_expectation([[0, 0, 1], [0, 0, 1]])
```

`propagate` accepts forward-order gates. Rust applies the reverse trajectory
without Python callbacks per gate or term. `step` accepts one gate in
Heisenberg order. `LocalRotation` uses $U=\exp(-i\,\mathrm{angle}\,P/2)$.
The first site's label occupies the low two bits. Propaq labels are I, X, Z, Y,
so generator 5 means XX. `LocalGate` accepts a physical 16 by 16 transfer matrix.

`budget` limits the total retained term count. `budget=None` disables top-K
selection. Coefficients of magnitude at most $10^{-15}$ are still removed.
Discarded coefficients are not renormalized. `discarded_bound` accumulates
normalized Hilbert-Schmidt truncation norms and excludes arithmetic error.

Use `product_expectation` for product-state readout with XYZ Bloch vectors.
`dense` exports a reference matrix for at most eight qubits. Integer keys label
moving-frame strings and require their frames for physical interpretation.

## Execution and extension boundary

| File | Responsibility |
| --- | --- |
| [kernels.py](kernels.py) | Six numeric definitions compiled through xDSL to LLVM |
| [buffer_compiler.py](buffer_compiler.py) | Example-local buffer frontend and LLVM adapter |
| [buffer_ops.py](buffer_ops.py) | Checked buffer operations for the local compiler |
| [native/src/state.rs](native/src/state.rs) | Rust sparse grouping, top-K selection, frames, and readout |
| [native/src/lib.rs](native/src/lib.rs) | Retained LLVM entry points and Python boundary |
| [model.py](model.py) | Input preparation and NumPy reference implementation |
| [replicate.py](replicate.py) | Paper circuit, exact reference, and measurements |

The LLVM kernels compute Gram reductions, polarization matrices, eigenframes,
merged actions, and coefficient-block updates. Python prepares physical gates
before propagation. It only receives the terms for explicit reference readout.
Input buffers reject writes and all buffer accesses have bounds checks.
The eigensolver uses cyclic Jacobi rotations with a finite iteration limit.

This demonstrates compiled execution without modifying the library. It also
exposes a limit of the current public API. Adaptive frames need operator-wide
statistics, which a term-local `Basis.conjugate` cannot provide.
The example therefore has its own serial Rust driver and buffer adapter.
The adapter reuses private propaq frontend and LLVM lowerer classes. These are
internal interfaces and require the matching source revision.
This is not a new basis class plugged into the parallel `Propagator` loop.
It does not integrate that loop's noise or truncation policies.

The six numeric definitions occupy about 226 lines, including documentation.
The compiler adapter and native driver add about 750 lines of scaffolding.
A public global-reduction hook would be needed to remove that scaffolding from
future examples. No such library API is added here.

Inspect the generated compiler levels after constructing `state` with

```python
print(state.program.ir)
print(state.program.llvm_ir)
```

## Replicate the paper comparison

The reproduction uses the open chain, field weights, two-site exponentials,
and odd/even schedule in Appendix B. The exact reference evolves the same
Trotter circuit as a full Pauli coefficient tensor. It does not use a continuous
Hamiltonian evolution as the reference.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m examples.papers.adaptive_frames.replicate \
    --sites 10 --strength 1 --time 1.5 --dt 0.05 \
    --budgets 256 1024 4096 16384 \
    --output examples/papers/adaptive_frames/results/lambda1-t1.5.json
```

Repeat with `--strength 0.25 --time 3` for the other Figure 3 endpoint.
The output records squared operator errors, term counts, accumulated bounds,
native execution times, exact-reference time, JIT time, and hardware metadata.
It saves the xDSL and LLVM source beside the JSON output.
Fixed and adaptive runs use the same serial sparse driver.
Reported timings exclude JIT compilation, transfer-matrix preparation, and
reference error evaluation. They are single samples, not performance benchmarks.

[run_amr.sbatch](run_amr.sbatch) runs the checks and both endpoint comparisons
on one AMR core. Set `PROPAQ_ENV` to an environment setup script and
`PROPAQ_VENV` to the prepared Python environment. Create the results directory
before submission. No machine-specific environment paths are embedded here.

See [RESULTS.md](RESULTS.md) for measured outcomes and their limits.

With the optional Matplotlib dependency installed, regenerate the saved figures with

```sh
python -m examples.papers.adaptive_frames.plot_results
```
