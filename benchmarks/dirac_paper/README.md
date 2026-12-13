# Dirac paper reproduction and Weyl usability

The [full interacting trajectory attempts](TRAJECTORY.md) now run direct
72-mode propagation on the full 6 x 6 lattice. Their
[checkpoint status](FULL_TRAJECTORY_STATUS.md) reports partial progress.
The completed results below are the earlier bounded validation cases.

The current engine is usable for the tested few-thousand-term physics models.
All five curves completed in 110 seconds on 64 physical cores of `amr-192`,
an AMD EPYC 7H12 node. Peak batch memory was about 411 MiB.

The target paper is [Dirac Propagation for Simulating Fermionic Observables under
Particle-Number-Conserving Unitaries](https://arxiv.org/abs/2611.32902).
It studies fermionic Dirac propagation rather than Weyl dynamics. Its free
Hubbard examples supply the revival targets. The interacting small-system runs
below check the same particle-sector cutoff principle at a reduced lattice size.

## Measured usability

| Calculation | Time points | Peak checkpoint terms | Propagation and readout |
| --- | --- | --- | --- |
| Free 6 x 6 Hubbard, two doublons | 121 | 1296 | 32.96 s |
| Free 6 x 6 Hubbard, six doublons | 121 | 1296 | 35.06 s |
| Interacting 2 x 2 Hubbard, U equal to one | 121 | 2704 | 13.88 s |
| Interacting 2 x 2 Hubbard, U equal to eight | 121 | 2704 | 14.45 s |
| Three-qudit Weyl clock model, local dimension four | 11 | 2048 | 0.83 s |

Each row is one measured trajectory with 64 workers. These are public API wall
times, including Python input and output conversion. They exclude combined
compiler and reference setup. Setup took about 2.94 seconds for the first free
case, 1.44 seconds for the first interacting case and 1.95 seconds for Weyl.
Later cases reused compiled programs. The separate free revival probes are
outside the table totals. These measurements do not establish optimal worker
counts or performance beyond the tested term counts.

See the [checked results](RESULTS.md), [raw curves](curves-22782221.jsonl),
[CSV data](physics_validation.csv), [PNG figure](physics_validation.png) and
[PDF figure](physics_validation.pdf).

## Reproduced free dynamics

The free cases use the paper's 6 x 6 periodic lattice, adjacent initial doublons,
second-order time step 0.1 and final time 12. They reproduce the revival physics
shown for two and six doublons. The numerical gate order is sorted undirected
lattice edges followed by the reverse order. No coefficient cutoff is used.
The hopping amplitude and reduced Planck constant are both one. Time is measured
in inverse hopping units. A hopping half-step uses rotation argument `-dt`.
An onsite interaction half-step uses `U * dt`. These arguments include the
backend's half-angle convention.

The free spin sectors are independent. The calculation therefore propagates a
36-mode one-body Dirac operator and reconstructs the doublon count by exact
Gaussian factorization. It is not a benchmark of direct 72-mode propagation of
the two-body doublon observable used in the paper.

Let $P$ be the diagonal projector onto the initially occupied sites of one spin.
If $V$ is the single-particle circuit unitary, the one-body matrix evolves as
$Q=VPV^{\dagger}$. The code obtains this matrix with the Dirac engine by
propagating the initial operator through the inverse circuit. Its diagonal
elements are the one-spin densities $q_i$. For identical initial spin sectors,
the doublon expectation is $N_d=\sum_i q_i^2$.

Independent single-particle matrix products provide the matched Trotter
reference. Dense diagonalization of the hopping matrix provides an exact
Hamiltonian reference. The maximum doublon discrepancy between propaq and
the matched Trotter reference is below $4\times10^{-14}$ for both curves.

At time $2\pi$, the two-doublon result is 1.993832682285 and the six-doublon
result is 5.981952387879. The exact Hamiltonian values are two and six. The
remaining differences arise from the time discretization. Propaq agrees with
the matching partial-step Trotter reference at the revival. The extra probe
does not alter the subsequent 0.1 time grid.

## Interacting cutoff validation

The two interacting cases use two doublons on a reduced 2 x 2 periodic graph.
The graph has unique undirected bonds, so it has four bonds rather than the
degree-four geometry of the paper's 6 x 6 lattice. The filling fraction also
differs. These are finite-size validation cases rather than reproductions of
the full interacting panels.

Modes are ordered in two spin blocks. `TwoPerSpeciesDirac.keep` retains at
most two annihilation operators in either block. Spin-preserving dynamics and
the fixed two-particle spin sectors make this projection exact for the target
expectation. No coefficient cutoff is used.

An independent fermionic occupation-bitstring construction builds a 36-state
fixed-spin reference. The maximum discrepancy from the matching dense Trotter
dynamics is below $4\times10^{-14}$. Separate exact-Hamiltonian curves expose
Trotter error rather than attributing it to propagation or weight projection.

## Separate Weyl control

The Weyl example is not a result from the fermionic paper. It is a growing
operator calculation for three dimension-four qudits with periodic couplings.
The Hamiltonian is

$$
H=\frac12\sum_j(X_j+X_j^{\dagger})+
\frac{0.7}{2}\sum_j(Z_j Z_{j+1}^{\dagger}+Z_{j+1} Z_j^{\dagger}).
$$

The initial state is $\lvert000\rangle$ and the observable is
$(Z_0+Z_0^{\dagger})/2$. The time step is 0.1 and the final time is one.
The general Weyl engine grows the observable from two strings to 2048 and
agrees with independent 64-dimensional dense Trotter evolution within
$2\times10^{-15}$.

## What remains unreplicated

The full interacting 6 x 6 Hubbard panels and molecular quenches have not been
reproduced here. The paper reports simulations with memory use up to about
1 TB. The present results do not justify extrapolation to those large retained
expansions. They demonstrate usable execution and reference accuracy for the
bounded cases above. No benchmark replay table replaces any physical action.

## Reproduction

Set `PROPAQ_ENV_SCRIPT`, `PROPAQ_VENV_ACTIVATE` and `ENGINE_PAPER_SOURCE` for
an immutable source snapshot and the existing benchmark environment. Submit
from the project root.

```bash
sbatch benchmarks/dirac_paper/amr.sbatch
```

The script requests 64 physical AMR cores on one node and verifies the CPU model.
The measured job is `22782221`. The raw metadata retain the native extension,
runner and model hashes along with the physical core identities.

Generate a checked summary with a new output filename.

```bash
python -m benchmarks.dirac_paper.report \
  benchmarks/dirac_paper/curves-22782221.jsonl \
  benchmarks/dirac_paper/REPRODUCED_RESULTS.md
```

Plotting requires an environment with Matplotlib. The simulation environment
does not need it. Use a new output prefix for the CSV export.

```bash
python -m benchmarks.dirac_paper.plot \
  benchmarks/dirac_paper/curves-22782221.jsonl \
  benchmarks/dirac_paper/reproduced_physics
```

See [verification](VERIFICATION.md) for numerical tests and tooling checks.
