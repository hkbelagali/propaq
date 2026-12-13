# Physics validation results

Host `amr-192` with 64 physical cores.
CPU model `AMD EPYC 7H12 64-Core Processor`.

Times are one measured trajectory per case, not repeated timing medians.
The public propagation API includes Python input and output conversion.
Reference state updates are outside the propagation clock. Combined setup
includes compiler warmup and reference construction. Readout is timed separately.

| Case | Workers | Steps | Gates per step | Peak checkpoint terms | Setup s | Propagation s | Readout s | Max error against matched Trotter reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 x 6 free Hubbard, D=2, factorized | 64 | 120 | 144 | 1296 | 2.943 | 32.929 | 0.032 | 9.770e-15 |
| 6 x 6 free Hubbard, D=6, factorized | 64 | 120 | 144 | 1296 | 0.008 | 35.025 | 0.033 | 3.775e-14 |
| 2 x 2 interacting Hubbard, U=1 | 64 | 120 | 24 | 2704 | 1.438 | 11.506 | 2.372 | 1.421e-14 |
| 2 x 2 interacting Hubbard, U=8 | 64 | 120 | 24 | 2704 | 0.010 | 11.978 | 2.474 | 3.197e-14 |
| 3-qudit Weyl clock control | 64 | 10 | 12 | 2048 | 1.949 | 0.695 | 0.136 | 1.998e-15 |

## Trotter error

This error compares the matched dense Trotter result with exact Hamiltonian
evolution. It is separate from the much smaller propagation error above.

| Case | Max observable difference from exact Hamiltonian evolution |
| --- | --- |
| 6 x 6 free Hubbard, D=2, factorized | 0.052663 |
| 6 x 6 free Hubbard, D=6, factorized | 0.203151 |
| 2 x 2 interacting Hubbard, U=1 | 0.022701 |
| 2 x 2 interacting Hubbard, U=8 | 0.052067 |

## Free revival probes

The extra probe uses the ordinary time grid up to 6.2 and a partial step to
reach exactly 2 pi. It does not modify the subsequent 0.1 time grid.

| Initial doublons | Time | Dirac factorized result | Matched Trotter result | Exact Hamiltonian result |
| --- | --- | --- | --- | --- |
| 2 | 6.283185307180 | 1.993832682285 | 1.993832682285 | 2.000000000000 |
| 6 | 6.283185307180 | 5.981952387879 | 5.981952387879 | 6.000000000000 |

## Scope

The free curves reproduce the revival physics using exact independent-spin
factorization. They use a 36-mode one-body Dirac expansion and reconstruct
the spinful doublon count from single-spin densities. They are not timings
of direct 72-mode two-body observable propagation in the original paper.
The interacting curves use a reduced 2 x 2 torus with unique undirected bonds.
They validate the per-species cutoff against a 36-state fixed-spin reference.
They do not reproduce the paper's interacting 6 x 6 panels.
The Weyl curve is a separate model because the paper contains no Weyl study.
Exact-Hamiltonian curves separate Trotter error from propagation error.
Gate ordering is the sorted lattice edge order followed by its reverse.
No coefficient cutoff is used. Free propagation has weight at most one.
Interacting propagation retains at most two annihilation operators per spin.
