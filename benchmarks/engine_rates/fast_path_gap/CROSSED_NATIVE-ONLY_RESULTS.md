# Paired AMR engine rates

Host `amr-192` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 80.560 | 58.834 | 1.37x | 69620 | unmeasured |
| Majorana | auto | 128 | 32768 | 64 | 18.990 | 16.863 | 1.13x | 242894 | unmeasured |
| Majorana | general | 128 | 32768 | 64 | 23.709 | 21.948 | 1.08x | 186626 | unmeasured |
| Pauli | auto | 128 | 32768 | 64 | 18.323 | 15.220 | 1.20x | 269127 | unmeasured |
| Pauli | general | 128 | 32768 | 64 | 23.147 | 17.609 | 1.31x | 232605 | unmeasured |
| Transfer | auto | 128 | 32768 | 64 | 23.517 | 23.377 | 1.01x | 175213 | unmeasured |
| Weyl | auto | 128 | 32768 | 64 | 78.710 | 66.028 | 1.19x | 62035 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.34x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.41x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.00x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.30x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.06x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 1.04x |
| Weyl | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.22x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 700034 | 7.314 |
| Majorana | auto | 128 | 32768 | 2492001 | 0.822 |
| Majorana | general | 128 | 32768 | 1612379 | 1.270 |
| Pauli | auto | 128 | 32768 | 411759 | 4.974 |
| Pauli | general | 128 | 32768 | 242873 | 8.432 |
| Transfer | auto | 128 | 32768 | 1351702 | 3.030 |
| Weyl | auto | 128 | 32768 | 352639 | 21.053 |
