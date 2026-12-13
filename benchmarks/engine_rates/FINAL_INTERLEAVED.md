# Paired AMR engine rates

Host `amr-190` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 1123.829 | 75.238 | 14.94x | 54441 | unmeasured |
| Majorana | auto | 128 | 32768 | 64 | 11.922 | 14.711 | 0.81x | 278422 | unmeasured |
| Majorana | general | 128 | 32768 | 64 | 19.634 | 20.053 | 0.98x | 204259 | unmeasured |
| Pauli | auto | 128 | 32768 | 64 | 18.671 | 17.255 | 1.08x | 237377 | unmeasured |
| Pauli | general | 128 | 32768 | 64 | 21.560 | 16.536 | 1.30x | 247703 | unmeasured |
| Transfer | auto | 128 | 32768 | 64 | 19.857 | 20.080 | 0.99x | 203981 | unmeasured |
| Weyl | auto | 128 | 32768 | 64 | 157.194 | 75.104 | 2.09x | 54538 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 349.00 | 3.25 | 15.24x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 0.80x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 0.94x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.34x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.05x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 0.85x |
| Weyl | auto | 128 | 32768 | 64 | 19.00 | 3.25 | 1.29x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 2335827 | 2.192 |
| Majorana | auto | 128 | 32768 | 2084449 | 0.983 |
| Majorana | general | 128 | 32768 | 2236194 | 0.916 |
| Pauli | auto | 128 | 32768 | 2107690 | 0.972 |
| Pauli | general | 128 | 32768 | 3118878 | 0.657 |
| Transfer | auto | 128 | 32768 | 3568779 | 1.148 |
| Weyl | auto | 128 | 32768 | 3249773 | 2.284 |
