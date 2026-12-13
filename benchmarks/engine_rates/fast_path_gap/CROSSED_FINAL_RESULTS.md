# Paired AMR engine rates

Host `amr-192` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 80.560 | 52.903 | 1.52x | 77424 | unmeasured |
| Majorana | auto | 128 | 32768 | 64 | 18.990 | 19.284 | 0.98x | 212404 | unmeasured |
| Majorana | general | 128 | 32768 | 64 | 23.709 | 21.903 | 1.08x | 187002 | unmeasured |
| Pauli | auto | 128 | 32768 | 64 | 18.323 | 17.313 | 1.06x | 236588 | unmeasured |
| Pauli | general | 128 | 32768 | 64 | 23.147 | 20.678 | 1.12x | 198089 | unmeasured |
| Transfer | auto | 128 | 32768 | 64 | 23.517 | 24.692 | 0.95x | 165886 | unmeasured |
| Weyl | auto | 128 | 32768 | 64 | 78.710 | 72.645 | 1.08x | 56383 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.72x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.23x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 1.14x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 1.23x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 0.91x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 1.11x |
| Weyl | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.08x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 624567 | 8.198 |
| Majorana | auto | 128 | 32768 | 1986825 | 1.031 |
| Majorana | general | 128 | 32768 | 2450403 | 0.836 |
| Pauli | auto | 128 | 32768 | 2806856 | 0.730 |
| Pauli | general | 128 | 32768 | 2162809 | 0.947 |
| Transfer | auto | 128 | 32768 | 996183 | 4.112 |
| Weyl | auto | 128 | 32768 | 2776645 | 2.674 |
