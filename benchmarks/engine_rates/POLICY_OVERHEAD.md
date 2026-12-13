# Native policy overhead and local depolarization

Job `22802617` completed on 64 physical cores of `amr-190`, an AMD EPYC 7H12
node. It used 32768 Pauli terms with 65 units and 40 noise layers. There
are no gate rotations or rejected terms in this controlled workload.

All policy definitions, native inputs, circuit inputs, code and parameters
were prepared before timing. One shared worker pool served every case. Each
case was warmed once. Nine measured repetitions alternated forward and reverse
case order. The raw runner used `bounded_weight=True`, matching the public
Pauli frontend.

Measured calls include native input-store setup, noise application, admission,
reclaim and native output collection. They exclude compilation and Python term
conversion. All retained keys and coefficients were checked outside timing
against independent exponential factors with absolute tolerance `2e-12`.

| Case | Median ms | Minimum ms | Maximum ms | Median difference from built-in |
| --- | --- | --- | --- | --- |
| builtin | 20.109 | 18.431 | 20.924 | +0.00% |
| llvm_weight_table | 21.289 | 16.641 | 26.455 | +5.87% |
| llvm_forced_term | 20.391 | 16.553 | 22.231 | +1.40% |
| llvm_key | 20.631 | 19.098 | 22.055 | +2.60% |
| llvm_cutoff | 20.316 | 19.135 | 21.632 | +1.03% |
| llvm_key_and_cutoff | 20.521 | 19.946 | 22.978 | +2.05% |
| llvm_depolarizing | 19.976 | 19.172 | 21.456 | -0.66% |

These are single-digit median differences with overlapping observed ranges.
The data do not establish a precise per-call LLVM cost or a universal bound.
The term-aware and custom-predicate cases include native policy dispatch.
The weight-table cases call compiled policy code during table preparation,
then use native table lookup while scaling coefficients.

This measurement does not cover gate emission decisions, arbitrary model
complexity, different retained term counts or other worker counts. The earlier
[public API comparison](COMPILED_POLICIES.md) included Python term conversion
and therefore concealed differences at this scale.

A diagnostic run with the raw runner default selected an unbounded-weight
resolution path for the built-in model. It is not the reference for this table.
The source now records the weight-bound setting explicitly.

See the [raw samples](policy-overhead-22802617.json) and
[job log](policy-overhead-22802617.log). The source snapshot is under
`benchmarks/engine_rates/snapshots/policy-overhead-bounded`.

## Depolarizing model

`DepolarizingNoise(probability=p)` implements independent local qubit channels
`E_p(rho) = (1-p) rho + p I Tr(rho)/2` before each layer. It is a compiled
policy with factor `(1-p)**weight`. The identity is preserved at `p=1`.
This physical definition requires the Pauli basis.

```python
from propaq import DepolarizingNoise, Pauli, Propagator

propagator = Propagator(
    basis=Pauli,
    noise=DepolarizingNoise(probability=0.01),
)
```

The noise and policy suite passed 116 tests. The 27 depolarizing tests include
independent two-qubit Kraus evolution, noncommuting layers, all coefficient
dtypes, one and four workers, invalid probabilities, wide keys and incompatible
basis rejection. Propagation with a bound model also succeeds after its Python
factor method is replaced with a failing stub.

Mypy passed on 93 source files. Ruff, formatting, notebook API checks and
shell syntax checks passed. No Rust code or native binary changed for this model.

Set `PROPAQ_ENV_SCRIPT`, `PROPAQ_VENV_ACTIVATE`, `PROPAQ_REPO_ROOT` and
`ENGINE_POLICY_SOURCE` to the environment and frozen source before submission.

```bash
sbatch benchmarks/engine_rates/policy_overhead.sbatch
```
