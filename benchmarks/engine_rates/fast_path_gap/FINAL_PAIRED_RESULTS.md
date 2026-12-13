# Paired AMR engine rates

Host `amr-192` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 79.731 | 53.252 | 1.50x | 76917 | unmeasured |
| Majorana | auto | 128 | 32768 | 64 | 18.398 | 19.088 | 0.96x | 214587 | unmeasured |
| Majorana | general | 128 | 32768 | 64 | 22.290 | 21.779 | 1.02x | 188071 | unmeasured |
| Pauli | auto | 128 | 32768 | 64 | 14.579 | 16.979 | 0.86x | 241235 | unmeasured |
| Pauli | general | 128 | 32768 | 64 | 18.156 | 20.956 | 0.87x | 195459 | unmeasured |
| Transfer | auto | 128 | 32768 | 64 | 22.649 | 22.114 | 1.02x | 185221 | unmeasured |
| Weyl | auto | 128 | 32768 | 64 | 79.605 | 71.212 | 1.12x | 57518 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.75x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.19x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.19x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.16x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 0.89x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 1.05x |
| Weyl | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.15x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 2476467 | 2.067 |
| Majorana | auto | 128 | 32768 | 2242560 | 0.913 |
| Majorana | general | 128 | 32768 | 2380168 | 0.860 |
| Pauli | auto | 128 | 32768 | 2622047 | 0.781 |
| Pauli | general | 128 | 32768 | 3006197 | 0.681 |
| Transfer | auto | 128 | 32768 | 4512566 | 0.908 |
| Weyl | auto | 128 | 32768 | 3043702 | 2.439 |
