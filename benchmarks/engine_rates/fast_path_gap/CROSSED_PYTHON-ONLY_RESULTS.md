# Paired AMR engine rates

Host `amr-192` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 80.560 | 67.153 | 1.20x | 60995 | unmeasured |
| Majorana | auto | 128 | 32768 | 64 | 18.990 | 19.539 | 0.97x | 209634 | unmeasured |
| Majorana | general | 128 | 32768 | 64 | 23.709 | 23.893 | 0.99x | 171429 | unmeasured |
| Pauli | auto | 128 | 32768 | 64 | 18.323 | 18.888 | 0.97x | 216859 | unmeasured |
| Pauli | general | 128 | 32768 | 64 | 23.147 | 22.451 | 1.03x | 182438 | unmeasured |
| Transfer | auto | 128 | 32768 | 64 | 23.517 | 23.639 | 0.99x | 173277 | unmeasured |
| Weyl | auto | 128 | 32768 | 64 | 78.710 | 86.928 | 0.91x | 47120 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.30x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.18x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.06x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.03x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.03x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 1.10x |
| Weyl | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 0.89x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 2343037 | 2.185 |
| Majorana | auto | 128 | 32768 | 2150784 | 0.952 |
| Majorana | general | 128 | 32768 | 2700568 | 0.758 |
| Pauli | auto | 128 | 32768 | 2977473 | 0.688 |
| Pauli | general | 128 | 32768 | 2826756 | 0.725 |
| Transfer | auto | 128 | 32768 | 3692053 | 1.109 |
| Weyl | auto | 128 | 32768 | 2936670 | 2.528 |
