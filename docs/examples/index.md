# Examples

The examples cover propagation, custom bases, surrogate models, and compiled
policy definitions. Install the `examples` extra to run all notebooks.

From a source checkout, run `python scripts/run_examples.py` to execute the
examples under the configured memory guard. Pass file paths to select examples.
The runner saves logs and executed notebooks under `target/examples`.

## Usage notebooks

- [Getting started](usage/01_getting_started.ipynb)
- [Pauli and Majorana propagation](usage/02_pauli_vs_majorana.ipynb)
- [Truncation pipelines](usage/03_truncation_pipelines.ipynb)
- [Variational surrogate](usage/04_variational_surrogate.ipynb)
- [Surrogate persistence](usage/05_surrogate_persistence.ipynb)
- [Term streaming](usage/06_term_streaming.ipynb)
- [Zero cutoff extrapolation](usage/07_zero_cutoff_extrapolation.ipynb)
- [Zero noise extrapolation](usage/08_zero_noise_extrapolation.ipynb)
- [Custom gate registration](usage/09_custom_gate_registration.ipynb)
- [Hybrid Schrodinger-Heisenberg simulation](usage/10_hybrid_schrodinger_heisenberg.ipynb)
- [Custom qudit basis](usage/11_custom_basis_qudit_weyl.ipynb)

## Compiled policy examples

These examples define policy methods in Python. The compiler checks and lowers
the methods through xDSL and LLVM. The batch notebook compares scalar and batch
decisions for the same generated inputs. Its timing is local to the machine
that runs it.

- [Noise models](https://github.com/hkbelagali/propaq/blob/main/examples/policies/01_noise_models.py)
- [Truncation models](https://github.com/hkbelagali/propaq/blob/main/examples/policies/02_truncation_models.py)
- [Batch policy evaluation](policies/03_batch_policy_performance.ipynb)

## Running notebooks

The documentation renders committed notebook outputs. It does not run notebook
cells during the site build.
