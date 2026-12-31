<!-- --8<-- [start:large-equal] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 100 qubits | 765 s | 12.4 s | 12.4 s | 12.3 s | 13.9 s | 12.3 s | 13.9 s | 12.4 s |
| Hubbard, 72 orbitals | 1687 s | 25.6 s | 25.2 s | 25.1 s | 25.6 s | 25.1 s | 25.2 s | 19.9 s |
| Kicked Ising, 127 qubits | 22.6 s | 1.15 s | 1.14 s | 1.13 s | 1.13 s | 1.12 s | 1.10 s | 592 ms |
<!-- --8<-- [end:large-equal] -->

<!-- --8<-- [start:large-equal-terms] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 100 qubits | 259,197,247 | 259,197,247 | 259,197,247 | 259,197,247 | 259,197,247 | 259,197,247 | 259,197,247 | 259,197,247 |
| Hubbard, 72 orbitals | 252,902,936 | 252,902,936 | 252,902,936 | 252,902,936 | 252,902,936 | 252,902,936 | 252,902,936 | 252,525,944 |
| Kicked Ising, 127 qubits | 27,671,254 | 27,671,254 | 27,671,254 | 27,671,254 | 27,671,254 | 27,671,254 | 27,671,254 | 27,671,254 |
<!-- --8<-- [end:large-equal-terms] -->

<!-- --8<-- [start:large-cutoff] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 20 steps | 291 s | 8.52 s | 7.97 s | 7.96 s | 7.97 s | 7.95 s | 7.92 s | 5.75 s |
| Hubbard, 20 steps | 2379 s | 22.9 s | 27.0 s | 26.1 s | 26.4 s | 26.2 s | 26.3 s | 26.0 s |
| Kicked Ising, 20 steps | 600 s | 32.0 s | 33.8 s | 33.3 s | 33.3 s | 33.3 s | 33.5 s | 16.6 s |
| Ising, 30 steps | 302 s | 6.07 s | 6.30 s | 6.29 s | 6.27 s | 6.28 s | 6.31 s | 5.64 s |
| Hubbard, 10 steps | 269 s | 2.99 s | 3.34 s | 3.31 s | 3.29 s | 3.30 s | 3.32 s | 2.89 s |
<!-- --8<-- [end:large-cutoff] -->

<!-- --8<-- [start:large-cutoff-terms] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 20 steps | 58,167,549 | 69,394,558 | 69,394,558 | 69,394,558 | 69,394,558 | 69,394,558 | 69,394,558 | 58,167,549 |
| Hubbard, 20 steps | 83,472,894 | 125,623,169 | 125,623,169 | 125,623,169 | 125,623,169 | 125,623,169 | 125,623,169 | 83,472,894 |
| Kicked Ising, 20 steps | 47,222,756 | 261,376,336 | 261,376,336 | 261,376,336 | 261,376,336 | 261,376,336 | 261,376,336 | 47,222,756 |
| Ising, 30 steps | 25,500,383 | 30,720,163 | 30,720,163 | 30,720,163 | 30,720,163 | 30,720,163 | 30,720,163 | 25,500,383 |
| Hubbard, 10 steps | 32,367,811 | 39,929,399 | 39,929,399 | 39,929,399 | 39,929,399 | 39,929,399 | 39,929,399 | 32,367,811 |
<!-- --8<-- [end:large-cutoff-terms] -->

<!-- --8<-- [start:large-packages] -->
| Case | propaq | PauliPropagation.jl | MajoranaPropagation.jl | monoprop | pyrauli |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ising, 20 steps | 5.69 s<br>58,167,549 | 13.2 s<br>58,167,549 | —<br>— | 7.46 s<br>69,394,558 | 286 s<br>58,167,873 |
| Hubbard, 20 steps | 26.3 s<br>83,472,894 | —<br>— | 496 s<br>83,472,894 | 15.6 s<br>125,623,169 | —<br>— |
| Kicked Ising, 20 steps | 16.8 s<br>47,222,756 | 44.6 s<br>47,222,756 | —<br>— | 109 s<br>868,705,239 | 639 s<br>47,222,090 |
| Ising, 30 steps | 5.65 s<br>25,500,383 | 12.5 s<br>25,500,383 | —<br>— | 4.92 s<br>30,720,163 | 277 s<br>25,496,942 |
| Hubbard, 10 steps | 2.93 s<br>32,367,811 | —<br>— | 73.2 s<br>32,367,811 | 2.06 s<br>39,929,399 | —<br>— |
<!-- --8<-- [end:large-packages] -->

<!-- --8<-- [start:accuracy] -->
| Steps | Exact value | Cutoff $10^{-4}$ | Cutoff $10^{-5}$ | Cutoff $10^{-6}$ |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.77268 | $1.1 \times 10^{-3}$ | $1.1 \times 10^{-4}$ | $2.9 \times 10^{-6}$ |
| 6 | 0.78083 | $2.6 \times 10^{-4}$ | $6.8 \times 10^{-6}$ | $6.1 \times 10^{-5}$ |
| 7 | 0.75990 | $3.8 \times 10^{-4}$ | $1.3 \times 10^{-3}$ | $1.9 \times 10^{-5}$ |
| 8 | 0.76518 | $8.2 \times 10^{-3}$ | $1.2 \times 10^{-3}$ | $8.1 \times 10^{-5}$ |
| 9 | 0.74423 | $1.3 \times 10^{-2}$ | $4.9 \times 10^{-3}$ | $1.3 \times 10^{-3}$ |
| 10 | 0.67529 | $9.0 \times 10^{-3}$ | $1.4 \times 10^{-2}$ | $2.7 \times 10^{-3}$ |
<!-- --8<-- [end:accuracy] -->

<!-- --8<-- [start:equal] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising | 13.9 s | 288 ms | 242 ms | 281 ms | 241 ms | 246 ms | 285 ms | 225 ms |
| Hubbard | 3.25 s | 78.4 ms | 101 ms | 77.2 ms | 77.1 ms | 78.7 ms | 78.7 ms | 77.8 ms |
| Kicked Ising | 942 ms | 122 ms | 125 ms | 123 ms | 124 ms | 122 ms | 120 ms | 104 ms |
| Kicked Ising with noise | 967 ms | 126 ms | 122 ms | 121 ms | 121 ms | 125 ms | 123 ms | 102 ms |
| Cluster Jastrow | 11.0 s | 424 ms | 372 ms | 294 ms | 304 ms | 393 ms | 294 ms | 199 ms |
| Hybrid contraction | 97.1 ms | 98.0 ms | 104 ms | 98.6 ms | 100 ms | 103 ms | 99.1 ms | 99.8 ms |
<!-- --8<-- [end:equal] -->

<!-- --8<-- [start:equal-terms] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising | 11,759,103 | 11,759,103 | 11,759,103 | 11,759,103 | 11,759,103 | 11,759,103 | 11,759,103 | 11,759,103 |
| Hubbard | 1,926,105 | 1,926,105 | 1,926,105 | 1,926,105 | 1,926,105 | 1,926,105 | 1,926,105 | 1,923,864 |
| Kicked Ising | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 |
| Kicked Ising with noise | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 | 664,546 |
| Cluster Jastrow | 5,171,816 | 5,171,816 | 5,171,816 | 5,171,816 | 5,171,816 | 5,171,816 | 5,171,816 | 5,171,816 |
| Hybrid contraction | 32,637 | 32,637 | 32,637 | 32,637 | 32,637 | 32,637 | 32,637 | 32,637 |
<!-- --8<-- [end:equal-terms] -->

<!-- --8<-- [start:cutoff] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 18 steps | 60.4 s | 1.66 s | 1.79 s | 1.78 s | 1.76 s | 1.81 s | 1.92 s | 968 ms |
| Hubbard, 10 steps | 18.5 s | 418 ms | 492 ms | 489 ms | 490 ms | 537 ms | 480 ms | 341 ms |
| Kicked Ising, 12 steps | 4.29 s | 230 ms | 254 ms | 250 ms | 248 ms | 256 ms | 250 ms | 328 ms |
<!-- --8<-- [end:cutoff] -->

<!-- --8<-- [start:cutoff-terms] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ising, 18 steps | 18,037,480 | 20,971,031 | 20,971,031 | 20,971,031 | 20,971,031 | 20,971,031 | 20,971,031 | 18,037,480 |
| Hubbard, 10 steps | 7,018,429 | 8,931,060 | 8,931,060 | 8,931,060 | 8,931,060 | 8,931,060 | 8,931,060 | 7,018,429 |
| Kicked Ising, 12 steps | 376,484 | 2,188,426 | 2,188,426 | 2,188,426 | 2,188,426 | 2,188,426 | 2,188,426 | 376,484 |
<!-- --8<-- [end:cutoff-terms] -->

<!-- --8<-- [start:surrogate] -->
| Case | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Surrogate build | 659 ms | 78.7 ms | 77.6 ms | 75.9 ms | 82.7 ms | 84.3 ms | 81.8 ms | 10.7 ms |
| Surrogate evaluation | 1.55 ms | 667 µs | 816 µs | 908 µs | 1.52 ms | 1.27 ms | 1.18 ms | 1.13 ms |
<!-- --8<-- [end:surrogate] -->

<!-- --8<-- [start:first] -->
| Case | First call | Later calls |
| --- | ---: | ---: |
| Ising, 100 qubits | 13.7 s | 12.4 s |
| Hubbard, 72 orbitals | 21.2 s | 19.9 s |
| Kicked Ising, 127 qubits | 1.54 s | 592 ms |
| Ising | 2.29 s | 225 ms |
| Hubbard | 860 ms | 77.8 ms |
| Kicked Ising | 987 ms | 104 ms |
| Kicked Ising with noise | 987 ms | 102 ms |
| Cluster Jastrow | 971 ms | 199 ms |
| Hybrid contraction | 145 ms | 99.8 ms |
<!-- --8<-- [end:first] -->

<!-- --8<-- [start:ising] -->
| Steps | propaq | PauliPropagation.jl | monoprop | pyrauli | pauli-prop, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 8.10 ms<br>626 | 6.68 ms<br>626 | 14.0 ms<br>627 | 12.3 ms<br>626 | 1.81 ms<br>621 |
| 6 | 20.5 ms<br>9,420 | 20.0 ms<br>9,420 | 25.6 ms<br>9,891 | 31.0 ms<br>9,420 | 34.4 ms<br>10,057 |
| 9 | 56.8 ms<br>93,732 | 30.8 ms<br>93,732 | 44.9 ms<br>99,273 | 117 ms<br>93,732 | 414 ms<br>102,172 |
| 12 | 103 ms<br>703,711 | 51.8 ms<br>703,711 | 102 ms<br>776,934 | 859 ms<br>703,708 | 4.05 s<br>834,142 |
| 15 | 238 ms<br>3,774,245 | 163 ms<br>3,774,245 | 343 ms<br>4,398,464 | 5.54 s<br>3,774,243 | 29.6 s<br>4,808,397 |
| 18 | 974 ms<br>18,037,480 | 1.12 s<br>18,037,480 | 2.03 s<br>20,971,031 | 35.7 s<br>18,037,681 | 178 s<br>24,553,032 |
| 21 | 4.30 s<br>60,591,662 | 6.48 s<br>60,591,662 | 8.45 s<br>72,777,181 | 146 s<br>60,591,774 | —<br>— |
<!-- --8<-- [end:ising] -->

<!-- --8<-- [start:kicked-ising] -->
| Steps | propaq | PauliPropagation.jl | monoprop | pyrauli | pauli-prop, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 69.4 ms<br>53,114 | 45.7 ms<br>53,114 | 57.1 ms<br>87,201 | 79.4 ms<br>53,114 | 112 ms<br>52,354 |
| 6 | 99.6 ms<br>112,365 | 35.9 ms<br>112,365 | 78.7 ms<br>519,499 | 200 ms<br>112,365 | 627 ms<br>109,581 |
| 7 | 132 ms<br>199,300 | 45.9 ms<br>199,300 | 109 ms<br>1,189,557 | 405 ms<br>199,303 | 1.66 s<br>190,507 |
| 8 | 161 ms<br>282,341 | 72.1 ms<br>282,341 | 149 ms<br>2,193,419 | 818 ms<br>282,341 | 3.34 s<br>268,207 |
| 9 | 203 ms<br>325,391 | 81.1 ms<br>325,391 | 205 ms<br>3,299,827 | 1.32 s<br>325,391 | 5.53 s<br>299,241 |
| 10 | 234 ms<br>320,431 | 98.7 ms<br>320,431 | 259 ms<br>4,270,526 | 1.89 s<br>320,431 | 7.89 s<br>282,354 |
<!-- --8<-- [end:kicked-ising] -->

<!-- --8<-- [start:hubbard] -->
| Steps | propaq | MajoranaPropagation.jl | monoprop |
| --- | ---: | ---: | ---: |
| 2 | 4.87 ms<br>4,049 | 4.38 ms<br>4,049 | 9.60 ms<br>4,775 |
| 4 | 31.6 ms<br>51,189 | 105 ms<br>51,189 | 19.2 ms<br>60,183 |
| 6 | 62.5 ms<br>343,057 | 475 ms<br>343,057 | 43.8 ms<br>411,002 |
| 8 | 119 ms<br>1,742,514 | 1.53 s<br>1,742,514 | 118 ms<br>2,141,900 |
| 10 | 341 ms<br>7,018,429 | 5.29 s<br>7,018,429 | 410 ms<br>8,931,060 |
<!-- --8<-- [end:hubbard] -->

<!-- --8<-- [start:rust-series] -->
| Benchmark | 0.1.2 | 0.1.3 | 0.1.4 | 0.1.5 | 0.1.6 | 0.1.7 | 0.1.8 | 0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MajoranaMonomial/commutes_with/8` | 5.07 ns | 5.13 ns | 5.18 ns | 5.10 ns | 5.06 ns | 5.65 ns | 5.10 ns | — |
| `MajoranaMonomial/commutes_with/40` | 5.09 ns | 5.04 ns | 5.16 ns | 5.07 ns | 5.05 ns | 5.20 ns | 5.04 ns | — |
| `MajoranaMonomial/commutes_with/80` | 5.11 ns | 5.04 ns | 5.22 ns | 5.13 ns | 5.05 ns | 5.14 ns | 5.09 ns | — |
| `MajoranaMonomial/commutes_with/128` | 5.11 ns | 5.05 ns | 5.28 ns | 5.17 ns | 5.04 ns | 5.32 ns | 5.14 ns | — |
| `MajoranaMonomial/compute_weight_for/8` | 271 ns | 270 ns | 266 ns | 269 ns | 271 ns | 265 ns | 270 ns | 257 ns |
| `MajoranaMonomial/compute_weight_for/40` | 444 ns | 449 ns | 435 ns | 443 ns | 446 ns | 437 ns | 442 ns | 437 ns |
| `MajoranaMonomial/compute_weight_for/80` | 505 ns | 504 ns | 494 ns | 499 ns | 496 ns | 492 ns | 502 ns | 497 ns |
| `MajoranaMonomial/compute_weight_for/128` | 493 ns | 491 ns | 481 ns | 491 ns | 490 ns | 484 ns | 489 ns | 491 ns |
| `MajoranaMonomial/matmul/8` | 171 ns | 170 ns | 171 ns | 173 ns | 171 ns | 171 ns | 171 ns | — |
| `MajoranaMonomial/matmul/40` | 185 ns | 185 ns | 185 ns | 187 ns | 185 ns | 185 ns | 185 ns | — |
| `MajoranaMonomial/matmul/80` | 201 ns | 200 ns | 200 ns | 201 ns | 200 ns | 199 ns | 200 ns | — |
| `MajoranaMonomial/matmul/128` | 202 ns | 204 ns | 202 ns | 203 ns | 202 ns | 202 ns | 202 ns | — |
| `MajoranaTermSum/add/10` | 181 ns | 111 ns | 113 ns | 113 ns | 110 ns | 114 ns | 128 ns | 85.5 ns |
| `MajoranaTermSum/add/100` | 177 ns | 119 ns | 119 ns | 118 ns | 114 ns | 118 ns | 120 ns | 72.5 ns |
| `MajoranaTermSum/add/1000` | 131 ns | 109 ns | 101 ns | 107 ns | 103 ns | 106 ns | 109 ns | 86.3 ns |
| `MajoranaTermSum/merge/10` | 2.51 µs | 2.78 µs | 2.63 µs | 2.75 µs | 2.66 µs | 2.65 µs | 2.64 µs | 3.79 µs |
| `MajoranaTermSum/merge/100` | 21.6 µs | 24.9 µs | 23.6 µs | 24.9 µs | 23.8 µs | 23.6 µs | 23.6 µs | 35.7 µs |
| `MajoranaTermSum/merge/1000` | 209 µs | 244 µs | 230 µs | 243 µs | 231 µs | 230 µs | 230 µs | 351 µs |
| `MajoranaTermSum/norm_squared/10` | 2.94 ns | 2.98 ns | 2.81 ns | 3.05 ns | 2.85 ns | 2.90 ns | 2.94 ns | 3.12 ns |
| `MajoranaTermSum/norm_squared/100` | 48.8 ns | 48.6 ns | 48.6 ns | 48.7 ns | 48.8 ns | 48.8 ns | 48.8 ns | 48.9 ns |
| `MajoranaTermSum/norm_squared/1000` | 770 ns | 771 ns | 771 ns | 770 ns | 771 ns | 771 ns | 771 ns | 772 ns |
| `PauliString/commutes_with/4` | 2.65 ns | 2.74 ns | 2.74 ns | 2.68 ns | 2.68 ns | 2.68 ns | 2.68 ns | — |
| `PauliString/commutes_with/20` | 2.65 ns | 2.71 ns | 2.65 ns | 2.68 ns | 2.71 ns | 2.68 ns | 2.68 ns | — |
| `PauliString/commutes_with/40` | 2.65 ns | 2.72 ns | 2.65 ns | 2.68 ns | 2.68 ns | 2.70 ns | 2.68 ns | — |
| `PauliString/commutes_with/64` | 2.65 ns | 2.74 ns | 2.65 ns | 2.76 ns | 2.82 ns | 2.68 ns | 2.68 ns | — |
| `PauliString/matmul/4` | 112 ns | 104 ns | 105 ns | 103 ns | 99.1 ns | 103 ns | 98.9 ns | — |
| `PauliString/matmul/20` | 113 ns | 104 ns | 103 ns | 105 ns | 98.8 ns | 105 ns | 99.2 ns | — |
| `PauliString/matmul/40` | 112 ns | 102 ns | 105 ns | 103 ns | 99.3 ns | 105 ns | 98.5 ns | — |
| `PauliString/matmul/64` | 112 ns | 103 ns | 105 ns | 103 ns | 99.0 ns | 104 ns | 98.7 ns | — |
| `PauliTermSum/add/10` | 272 ns | 195 ns | 192 ns | 208 ns | 193 ns | 207 ns | 209 ns | 127 ns |
| `PauliTermSum/add/100` | 275 ns | 201 ns | 196 ns | 195 ns | 194 ns | 196 ns | 202 ns | 132 ns |
| `PauliTermSum/add/1000` | 626 ns | 573 ns | 538 ns | 493 ns | 580 ns | 513 ns | 530 ns | 510 ns |
| `PauliTermSum/merge/10` | 1.01 µs | 1.13 µs | 1.15 µs | 1.12 µs | 1.15 µs | 1.15 µs | 1.14 µs | 1.13 µs |
| `PauliTermSum/merge/100` | 7.06 µs | 9.27 µs | 9.25 µs | 9.24 µs | 9.28 µs | 9.27 µs | 9.29 µs | 9.76 µs |
| `PauliTermSum/merge/1000` | 59.7 µs | 83.8 µs | 84.1 µs | 84.0 µs | 84.4 µs | 84.0 µs | 84.0 µs | 90.3 µs |
| `PauliTermSum/norm_squared/10` | 2.88 ns | 2.98 ns | 2.84 ns | 2.85 ns | 2.79 ns | 2.83 ns | 2.81 ns | 3.10 ns |
| `PauliTermSum/norm_squared/100` | 48.7 ns | 48.6 ns | 48.7 ns | 48.7 ns | 48.7 ns | 48.8 ns | 48.7 ns | 49.0 ns |
| `PauliTermSum/norm_squared/1000` | 771 ns | 771 ns | 770 ns | 770 ns | 777 ns | 771 ns | 770 ns | 771 ns |
| `engine/ising_6/1` | 35.3 s | 8.40 s | 8.41 s | 8.40 s | 8.39 s | 8.41 s | 8.37 s | 10.1 s |
| `engine/ising_6/64` | 13.0 s | 356 ms | 322 ms | 329 ms | 321 ms | 328 ms | 339 ms | 250 ms |
| `engine/merge_1048576/1` | 2.81 s | 855 ms | 858 ms | 870 ms | 870 ms | 859 ms | 866 ms | 734 ms |
| `engine/merge_1048576/64` | 555 ms | 53.3 ms | 47.7 ms | 49.9 ms | 45.8 ms | 47.9 ms | 49.0 ms | 20.3 ms |
| `engine/merge_65536/1` | 103 ms | 44.2 ms | 44.7 ms | 44.8 ms | 44.8 ms | 44.7 ms | 44.7 ms | 41.8 ms |
| `engine/merge_65536/64` | 110 ms | 5.73 ms | 4.42 ms | 6.33 ms | 7.12 ms | 4.95 ms | 5.62 ms | 6.68 ms |
<!-- --8<-- [end:rust-series] -->

<!-- --8<-- [start:rust-components] -->
| Benchmark | Time | Elements | Time per element |
| --- | ---: | ---: | ---: |
| `bitset/and_count/1` | 20.7 ns | — | — |
| `bitset/and_count/4` | 22.5 ns | — | — |
| `bitset/and_count/16` | 87.6 ns | — | — |
| `bitset/xor/1` | 20.9 ns | — | — |
| `bitset/xor/4` | 22.1 ns | — | — |
| `bitset/xor/16` | 87.0 ns | — | — |
| `hybrid/environments/8` | 148 µs | — | — |
| `hybrid/environments/16` | 741 µs | — | — |
| `hybrid/environments/32` | 4.96 ms | — | — |
| `hybrid/terms/8` | 37.1 ms | 4,096 | 9.06 µs |
| `hybrid/terms/16` | 188 ms | 4,096 | 45.9 µs |
| `hybrid/terms/32` | 1.20 s | 4,096 | 294 µs |
| `kernels/action/binary` | 40.3 ms | 8,571,095 | 4.70 ns |
| `kernels/action/general` | 179 ms | 8,571,095 | 20.8 ns |
| `kernels/clifford/frame` | 170 ms | 22,329,469 | 7.60 ns |
| `kernels/clifford/terms` | 169 ms | 22,329,469 | 7.58 ns |
| `kernels/key_words/1` | 35.5 ms | 4,243,239 | 8.36 ns |
| `kernels/key_words/2` | 41.4 ms | 8,571,095 | 4.83 ns |
| `kernels/key_words/4` | 47.0 ms | 17,226,807 | 2.73 ns |
| `kernels/key_words/8` | 62.3 ms | 34,538,231 | 1.80 ns |
| `kernels/load/4096` | 479 µs | 4,096 | 117 ns |
| `kernels/load/65536` | 15.5 ms | 65,536 | 236 ns |
| `kernels/load/1048576` | 333 ms | 1,048,576 | 318 ns |
| `kernels/policy/coefficient` | 41.5 ms | 8,571,095 | 4.84 ns |
| `kernels/policy/coefficient_noise` | 37.7 ms | 7,637,842 | 4.94 ns |
| `kernels/policy/coefficient_weight` | 29.4 ms | 6,250,928 | 4.70 ns |
| `surrogate/build/3` | 560 µs | — | — |
| `surrogate/build/4` | 2.47 ms | — | — |
| `surrogate/build/5` | 9.85 ms | — | — |
| `surrogate/evaluate/3` | 523 ns | 133 | 3.93 ns |
| `surrogate/evaluate/4` | 4.54 µs | 1,300 | 3.49 ns |
| `surrogate/evaluate/5` | 29.2 µs | 7,325 | 3.99 ns |
| `term_file/read` | 8.18 ms | 65,536 | 125 ns |
| `term_file/write` | 94.4 ms | 65,536 | 1.44 µs |
<!-- --8<-- [end:rust-components] -->
