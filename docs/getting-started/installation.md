# Installation

propaq requires **Python 3.11 or newer**.

## From PyPI

```bash
pip install propaq
```

A compatible pre-built wheel does not require a Rust toolchain. If no wheel
matches the platform and Python version, installation builds from source and
requires the source-build tools below.

## Optional extras

The core install includes `xdsl`, `llvmlite`, `numpy`, `scipy`, `qiskit`, and
`tqdm`. Optional extras add framework integrations and other features.

| Extra | Install | Enables |
| --- | --- | --- |
| `cirq` | `pip install "propaq[cirq]"` | Building circuits from Cirq, and [`register_cirq_gate`][propaq.circuits.register_cirq_gate] |
| `ffsim` | `pip install "propaq[ffsim]"` | The `from_ffsim_*` circuit constructors and [`MajoranaTermSum.from_ffsim`][propaq.datatypes.MajoranaTermSum.from_ffsim] |
| `openfermion` | `pip install "propaq[openfermion]"` | Converting OpenFermion fermionic operators into propaq observables |
| `hybrid` | `pip install "propaq[hybrid]"` | [`propaq.hybrid`][propaq.hybrid] for hybrid Schrodinger-Heisenberg expectation values against a `quimb` MPS |
| `examples` | `pip install "propaq[examples]"` | Everything needed to run the [example notebooks](../tutorials/index.md), including `cirq`, `ffsim`, `hybrid`, `matplotlib`, `cmcrameri`, `qiskit-nature`, `jupyter`, and `ipywidgets` |
| `dev` | `pip install "propaq[dev]"` | `pytest`, `ruff`, `mypy`, `coverage`, `maturin` |
| `docs` | `pip install "propaq[docs]"` | This documentation site |

```bash
pip install "propaq[cirq,ffsim,openfermion,hybrid]"
```
## From source

Building from source requires a [Rust toolchain](https://rustup.rs). The
extension module is compiled by [maturin](https://www.maturin.rs).

```bash
git clone https://github.com/hkbelagali/propaq
cd propaq
pip install -e ".[dev]"
```

To rebuild the Rust backend after changing Rust sources.

=== "Development build"

    ```bash
    maturin develop
    ```

=== "Optimised build"

    ```bash
    maturin develop --release
    ```

=== "Wheel"

    ```bash
    maturin build --release
    pip install target/wheels/propaq-*.whl
    ```

Use a release build for performance measurements. Debug-build timings do not
represent release performance. The Rust extension must match the target
platform. Basis and policy kernels are compiled by LLVM for the running host.
CPU-specific build flags can restrict portability between machines.

## Verifying the install

```python
import propaq

print(propaq.__version__)
```

## Thread count, BLAS, and CPU Pinning

The default OpenBLAS thread count can cause performance regressions in some
environments. If the propagation engine runs slowly, set OpenBLAS to use one
thread.

```python
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # before numpy is imported
```

Additionally, the Rust backend pins each thread to a single CPU core by default. This is to 
maintain good cache locality and avoid performance loss due to thread migration. If you wish to disable this 
behavior, disable `pin_threads` in [`PauliPropagator`][propaq.propagators.PauliPropagator] or [`MajoranaPropagator`][propaq.propagators.MajoranaPropagator].
