# Paired AMR engine rates

Host `amr-192` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Pooled source campaigns are listed in each metadata record.
Small differences need repeated interleaved campaigns before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weyl | auto | 128 | 32768 | 64 | 77.631 | 63.495 | 1.22x | 64509 | unmeasured |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weyl | auto | 128 | 32768 | 64 | 3.25 | 3.25 | 1.26x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Weyl | auto | 128 | 32768 | 3117767 | 2.381 |
