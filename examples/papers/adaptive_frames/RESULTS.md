# Adaptive-frame replication results

The compiled example reproduces the error-reduction gains at two Figure 3
endpoints of [the paper](https://arxiv.org/html/2611.11647v1#S5.SS1).
All added implementation and result files are under this example directory.
No paper-specific changes remain in propaq source or its production extension.

## Setup

Slurm job 22804432 completed on `amr-000` on 2026-12-12. It used one physical CPU
core, Python 3.12.3, float64 coefficients, and one NumPy/BLAS thread.
The sparse driver is serial Rust. Six xDSL kernels compile through the shared
LLVM lowerer and execute as native code. Python prepares gates and evaluates
the exact reference outside the measured propagation interval.

Both cases use 10 sites with open boundaries, central Z, Trotter step 0.05,
and top-K selection after each full two-qubit gate. The bond Hamiltonians,
boundary field weights, and odd/even schedule follow Appendix B.
The reference propagates all $4^{10}$ laboratory Pauli coefficients without truncation.
It is rotated into the retained frames to calculate normalized squared
Hilbert-Schmidt error. This avoids comparing raw coefficients in different frames.

## Results at 16,384 strings

| Field strength | Time | Fixed squared error | Adaptive squared error | Error reduction | Paper gain |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.5 | 8.7357e-4 | 3.7497e-5 | 23.30x | About 23x |
| 0.25 | 3 | 5.5732e-7 | 1.9680e-8 | 28.32x | About 28x |

The paper quotes 8.8e-4 and 3.8e-5 for the first case. Our errors are within
1.4 percent of those quoted values. This is close numerical agreement rather
than a bitwise reproduction of the authors' implementation.

| Field strength | Fixed native time | Adaptive native time | Added time | Exact-reference time | Cold kernel JIT |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.796 s | 4.266 s | 12.4 percent | 2.025 s | 0.848 s |
| 0.25 | 8.287 s | 8.878 s | 7.1 percent | 3.824 s | 0.843 s |

These are single-run measurements of the same example driver with adaptation
disabled or enabled. They exclude JIT, input preparation, error evaluation,
and Rust compilation. They do not compare propaq's parallel engine with the
authors' implementation. Slurm reported MaxRSS of 241,184 KiB for the batch job.

![Measured error against retained string budget](results/figure3-endpoints.png)

The figure includes budgets 256, 1,024, 4,096, and 16,384. Only two times and
field strengths were checked. The full figures, larger chains, two-dimensional
model, and random Clifford circuits were not reproduced.

## Validation and artifacts

All 10 focused tests passed on AMR. They check LLVM buffer permissions and
bounds, empty Gram reductions, proper eigenframes, dense reference agreement,
truncation bounds, product-state readout, multiword keys, failed-step rollback,
and the paper's full bond gates. The small product example compressed 16 strings
to one while preserving its dense operator.
The final check job 22805098 also passed all 10 tests on `amr-000` after cleanup.

The standalone Rust build, Clippy with warnings denied, Ruff, and source type
checks also pass. The type check covers the five implementation modules with
imported-library diagnostics suppressed through `--follow-imports=silent`.

- [First case JSON](results/lambda1-t1.5.json)
- [Second case JSON](results/lambda0.25-t3.json)
- [AMR log](results/adaptive-frames-22804432.log)
- [Final check log](results/adaptive-frames-checks-22805098.log)
- [Figure PDF](results/figure3-endpoints.pdf)
- [Generated xDSL](results/kernels.xdsl)
- [Generated LLVM](results/kernels.ll)

The first AMR attempt failed on import because the parent Cargo configuration
compiled the driver for the newer development CPU. The local build script now
uses a portable x86-64 target. The successful run uses that build and compiles
the LLVM kernels on AMR itself.

## Adoption boundary

The paper's numeric definitions fit in [kernels.py](kernels.py).
The current public basis API has no operator-wide reduction and frame-update
stage. The example therefore also includes its own compiler adapter and serial
native driver. The adapter uses private compiler classes from this checkout.
This demonstrates a working xDSL/LLVM route without changing the library,
but it is not a drop-in basis definition for the existing parallel propagator.
