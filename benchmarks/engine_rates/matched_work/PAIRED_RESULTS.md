# Matched-work action replay

Host `amr-192` with 64 physical cores.
CPU model `AMD EPYC 7H12 64-Core Processor`.

Real and replay variants share native inputs, worker pool and row selection.
Both controls reproduce the ordered captured general-ABI branches exactly.
Every source key and gate is checked. Binary real actions retain their native
formula and floating-point evaluation order. Final term counts and expectations
must agree, as must physical visits, routed contributions and merge hits.
Arena replay uses the general callback interface with precomputed branches.
Fixed replay writes those same branches through the fixed-capacity interface.
Both retain the real basis ingestion and readout queries.

Wall times include native ingestion, eight gates and expectation readout.
They exclude input conversion, capture, table compilation, validation and logging.
Each process alternates variant order using one worker pool. Process replicates
reverse basis and path order. All retained samples are pooled before medians.

## Full native runtime

| Basis | Path | Bits | Terms | Workers | Samples | Real ms | Arena replay ms | Fixed replay ms | Real / arena | Real / fixed | Fixed updates per core-second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 128 | 32768 | 64 | 14 | 72.547 | 27.379 | 20.999 | 2.65x | 3.45x | 195054 |
| Majorana | auto | 128 | 32768 | 64 | 14 | 20.018 | 26.722 | 20.401 | 0.75x | 0.98x | 200773 |
| Majorana | general | 128 | 32768 | 64 | 14 | 24.143 | 23.729 | 20.580 | 1.02x | 1.17x | 199033 |
| Pauli | auto | 128 | 32768 | 64 | 14 | 20.002 | 21.876 | 16.280 | 0.91x | 1.23x | 251603 |
| Pauli | general | 128 | 32768 | 64 | 14 | 23.060 | 23.644 | 19.004 | 0.98x | 1.21x | 215538 |
| Weyl | auto | 128 | 32768 | 64 | 14 | 90.668 | 28.262 | 20.171 | 3.21x | 4.49x | 203063 |

## Process CPU time

| Basis | Path | Real CPU ms | Arena replay CPU ms | Fixed replay CPU ms |
| --- | --- | --- | --- | --- |
| Dirac | auto | 2186.595 | 531.731 | 316.424 |
| Majorana | auto | 204.816 | 396.533 | 276.104 |
| Majorana | general | 431.218 | 420.604 | 285.284 |
| Pauli | auto | 209.896 | 350.582 | 254.281 |
| Pauli | general | 410.106 | 422.343 | 234.891 |
| Weyl | auto | 2808.358 | 628.937 | 328.834 |

## Wall-time variation

The node is shared. Retained ranges show scheduling and system variation.
These ranges are observed samples rather than confidence intervals.

| Basis | Path | Real min-max ms | Arena min-max ms | Fixed min-max ms |
| --- | --- | --- | --- | --- |
| Dirac | auto | 49.511-160.809 | 22.510-60.275 | 12.599-87.390 |
| Majorana | auto | 10.536-56.287 | 14.996-50.755 | 12.661-41.828 |
| Majorana | general | 21.417-49.813 | 21.617-67.439 | 19.356-67.131 |
| Pauli | auto | 10.636-60.367 | 14.873-56.484 | 12.193-58.814 |
| Pauli | general | 22.045-82.364 | 20.740-53.359 | 17.840-47.233 |
| Weyl | auto | 63.765-169.312 | 22.747-49.667 | 12.366-62.462 |

## Equal physical work

These counts must match across all three variants and process replicates.

| Basis | Path | Logical updates | Visits | Routed contributions | Merge hits | Captured source-gate rows | Capacity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 262144 | 262144 | 327680 | 327680 | 131072 | 4 |
| Majorana | auto | 262144 | 131072 | 131072 | 131072 | 131072 | 2 |
| Majorana | general | 262144 | 262144 | 131072 | 131072 | 131072 | 2 |
| Pauli | auto | 262144 | 131072 | 131072 | 131072 | 131072 | 2 |
| Pauli | general | 262144 | 262144 | 131072 | 131072 | 131072 | 2 |
| Weyl | auto | 262144 | 262144 | 475136 | 475136 | 131072 | 4 |

## Limits

Replay is an attainable calibration for this finite closed workload.
It is not a general implementation of any algebra or a theoretical lower bound.
The table is small and warm. Real gate preparation still has a nonzero cost.
Lookup, ABI, batching and cache effects remain in the controls. Runtime ratios
measure ablations. Their differences are not exact additive phase costs.
Binary real actions retain their direct update path while replay follows its
specified ABI. Equal work does not mean equal instructions or memory traffic.
A faster replay establishes remaining opportunity for this work signature,
not a guaranteed production speedup or a universal cross-basis rate.
