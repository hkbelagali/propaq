# Examples

## General Usage
The examples in this section are rendered notebooks. To see the interactive versions, check out these
[`examples/`](https://github.com/hkbelagali/propaq/tree/main/examples)!

Run `pip install "propaq[examples]"` to get everything the notebooks need (`cirq`,
`ffsim`, `hybrid`, `matplotlib`, `qiskit-nature`, `jupyter`, `ipywidgets`), then run them locally.

Start at the top, the notebooks build on each other!

From a source checkout, run `python scripts/run_examples.py` to execute all
notebooks and Python examples serially under the memory guard. Pass individual
paths to select examples. Logs and executed notebooks are saved in `target/examples`.
The runner uses one CPU and one Cargo job to keep memory use predictable.
Plugin notebooks additionally require their C, Rust, or Julia toolchains.
Julia AOT image generation exceeded the default 1500 MiB guard during validation.
That notebook remains unverified within this budget. Run cold AOT builds with a
memory guard sized for an adequately provisioned build node.

<div class="grid cards" markdown>

-   __[1. Getting started](usage/01_getting_started.ipynb)__

    ---

    The basics end to end. Build a circuit, choose an observable, propagate,
    read off an expectation value.

-   __[2. Pauli vs Majorana propagation](usage/02_pauli_vs_majorana.ipynb)__

    ---

    The same unitary cluster Jastrow (UCJ) ansatz propagated in the Pauli and Majorana bases.

-   __[3. Truncation pipelines](usage/03_truncation_pipelines.ipynb)__

    ---

    Merging versus truncation, and how to compose weight, coefficient and
    budget truncators to keep branching under control.

-   __[4. Variational quantum circuits](usage/04_variational_surrogate.ipynb)__

    ---

    Compile a parameterized ansatz into a surrogate model once, then drive it
    with a SciPy optimiser as a cost function.

-   __[5. Surrogate model persistence](usage/05_surrogate_persistence.ipynb)__

    ---

    Save a compiled surrogate to disk and reload it in another process, paying
    the build cost only once.

-   __[6. Term streaming](usage/06_term_streaming.ipynb)__

    ---

    Write a propagated term sum to disk and read it back lazily, one term at a
    time, when it is too large to hold in memory.

-   __[7. Zero cutoff extrapolation](usage/07_zero_cutoff_extrapolation.ipynb)__

    ---

    Sweep a truncation cutoff and extrapolate to zero to estimate the
    untruncated expectation value.

-   __[8. Zero noise extrapolation](usage/08_zero_noise_extrapolation.ipynb)__

    ---

    The same idea applied to the damping rate, recovering the noiseless
    expectation value from a sweep of noisy runs.

-   __[9. Custom gate registration](usage/09_custom_gate_registration.ipynb)__

    ---

    Replace the transpile-based fallback for a gate with a hand-written
    generator decomposition, and let propaq validate it.

-   __[10. Hybrid Schrodinger-Heisenberg](usage/10_hybrid_schrodinger_heisenberg.ipynb)__

    ---

    Split a circuit in two, propagate one half and build the other as an MPS,
    then contract them in one native call.

-   __[11. Propagating in a custom basis](usage/11_custom_basis_qudit_weyl.ipynb)__

    ---

    Define the qudit Weyl-Heisenberg basis with ordinary Python methods, compile
    its IR to native kernels, and check it against exact dense simulation, a
    closed-form solution, and propaq's own Pauli propagator.

</div>

## Native plugins

Writing noise models and truncation policies against the
[plugin ABI](../guides/plugins.md), in each supported language.

<div class="grid cards" markdown>

-   __[C plugins](plugins/01_c_plugins.ipynb)__

    ---

    Build every C plugin under `examples/plugins/c/`, load each through
    `NativeNoiseModel` / `NativeTruncator`, and check it against its built-in
    equivalent.

-   __[Rust plugins](plugins/02_rust_plugins.ipynb)__

    ---

    The Rust counterpart. Each plugin is a standalone `cdylib` crate.

-   __[Julia AOT plugins](plugins/03_julia_aot_plugins.ipynb)__

    ---

    Julia plugins AOT-compiled with `PackageCompiler.jl`, loaded by propaq as
    plain C ABI libraries.

-   __[Batch ABI benchmark](plugins/04_batch_abi_benchmark.ipynb)__

    ---

    Measures the benefit of amortizing FFI overhead by batching calls to a plugin.

</div>

!!! info "These notebooks are not executed at build time"

    The documentation renders each notebook's **committed** outputs rather than
    re-running it.
