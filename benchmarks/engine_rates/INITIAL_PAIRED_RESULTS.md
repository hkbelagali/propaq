# Paired AMR engine rates

Host `amr-190` with 64 physical cores.

All rows use complex128 and medians of retained wall-time samples.
The capacity denominator uses active worker cores. The reservation is 64 cores.
Baseline and candidate run in this order on the same allocation.
Small differences need an interleaved follow-up before attribution.

| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 64 | 4096 | 1 | 3567.924 | 304.021 | 11.74x | 107782 | 1.00x |
| Dirac | auto | 64 | 4096 | 8 | 554.609 | 44.873 | 12.36x | 91280 | 6.78x |
| Dirac | auto | 64 | 4096 | 64 | 186.320 | 14.164 | 13.15x | 36148 | 21.46x |
| Dirac | auto | 64 | 32768 | 1 | 29119.257 | 2497.699 | 11.66x | 104954 | 1.00x |
| Dirac | auto | 64 | 32768 | 8 | 4397.899 | 327.591 | 13.42x | 100027 | 7.62x |
| Dirac | auto | 64 | 32768 | 64 | 1012.285 | 69.673 | 14.53x | 58789 | 35.85x |
| Dirac | auto | 128 | 4096 | 1 | 4326.788 | 366.485 | 11.81x | 89412 | 1.00x |
| Dirac | auto | 128 | 4096 | 8 | 624.337 | 51.413 | 12.14x | 79669 | 7.13x |
| Dirac | auto | 128 | 4096 | 64 | 213.931 | 14.873 | 14.38x | 34424 | 24.64x |
| Dirac | auto | 128 | 32768 | 1 | 34758.525 | 3001.620 | 11.58x | 87334 | 1.00x |
| Dirac | auto | 128 | 32768 | 8 | 5172.321 | 395.644 | 13.07x | 82822 | 7.59x |
| Dirac | auto | 128 | 32768 | 64 | 1068.317 | 73.807 | 14.47x | 55496 | 40.67x |
| Majorana | auto | 64 | 4096 | 1 | 2.752 | 3.142 | 0.88x | 10430373 | 1.00x |
| Majorana | auto | 64 | 4096 | 8 | 2.039 | 2.549 | 0.80x | 1606947 | 1.23x |
| Majorana | auto | 64 | 4096 | 64 | 4.135 | 4.901 | 0.84x | 104462 | 0.64x |
| Majorana | auto | 64 | 32768 | 1 | 16.986 | 25.244 | 0.67x | 10384286 | 1.00x |
| Majorana | auto | 64 | 32768 | 8 | 8.507 | 16.757 | 0.51x | 1955441 | 1.51x |
| Majorana | auto | 64 | 32768 | 64 | 14.388 | 19.130 | 0.75x | 214118 | 1.32x |
| Majorana | auto | 128 | 4096 | 1 | 2.232 | 2.748 | 0.81x | 11925354 | 1.00x |
| Majorana | auto | 128 | 4096 | 8 | 1.441 | 1.801 | 0.80x | 2274206 | 1.53x |
| Majorana | auto | 128 | 4096 | 64 | 4.591 | 3.975 | 1.15x | 128800 | 0.69x |
| Majorana | auto | 128 | 32768 | 1 | 23.505 | 19.675 | 1.19x | 13323745 | 1.00x |
| Majorana | auto | 128 | 32768 | 8 | 13.118 | 9.451 | 1.39x | 3467101 | 2.08x |
| Majorana | auto | 128 | 32768 | 64 | 11.428 | 14.981 | 0.76x | 273404 | 1.31x |
| Majorana | general | 64 | 4096 | 1 | 14.441 | 15.139 | 0.95x | 2164518 | 1.00x |
| Majorana | general | 64 | 4096 | 8 | 4.036 | 4.160 | 0.97x | 984672 | 3.64x |
| Majorana | general | 64 | 4096 | 64 | 4.911 | 4.999 | 0.98x | 102427 | 3.03x |
| Majorana | general | 64 | 32768 | 1 | 116.241 | 122.052 | 0.95x | 2147813 | 1.00x |
| Majorana | general | 64 | 32768 | 8 | 23.491 | 30.724 | 0.76x | 1066531 | 3.97x |
| Majorana | general | 64 | 32768 | 64 | 19.458 | 21.324 | 0.91x | 192084 | 5.72x |
| Majorana | general | 128 | 4096 | 1 | 14.642 | 15.615 | 0.94x | 2098508 | 1.00x |
| Majorana | general | 128 | 4096 | 8 | 3.444 | 4.001 | 0.86x | 1023828 | 3.90x |
| Majorana | general | 128 | 4096 | 64 | 5.133 | 4.961 | 1.03x | 103213 | 3.15x |
| Majorana | general | 128 | 32768 | 1 | 119.146 | 123.430 | 0.97x | 2123835 | 1.00x |
| Majorana | general | 128 | 32768 | 8 | 28.686 | 25.076 | 1.14x | 1306753 | 4.92x |
| Majorana | general | 128 | 32768 | 64 | 19.738 | 18.017 | 1.10x | 227338 | 6.85x |
| Pauli | auto | 64 | 4096 | 1 | 2.855 | 2.872 | 0.99x | 11410210 | 1.00x |
| Pauli | auto | 64 | 4096 | 8 | 2.545 | 2.585 | 0.98x | 1584543 | 1.11x |
| Pauli | auto | 64 | 4096 | 64 | 4.746 | 4.630 | 1.02x | 110575 | 0.62x |
| Pauli | auto | 64 | 32768 | 1 | 17.086 | 21.531 | 0.79x | 12175234 | 1.00x |
| Pauli | auto | 64 | 32768 | 8 | 10.933 | 15.724 | 0.70x | 2083943 | 1.37x |
| Pauli | auto | 64 | 32768 | 64 | 14.523 | 18.405 | 0.79x | 222549 | 1.17x |
| Pauli | auto | 128 | 4096 | 1 | 1.784 | 1.791 | 1.00x | 18300236 | 1.00x |
| Pauli | auto | 128 | 4096 | 8 | 1.457 | 1.252 | 1.16x | 3272381 | 1.43x |
| Pauli | auto | 128 | 4096 | 64 | 4.399 | 3.614 | 1.22x | 141686 | 0.50x |
| Pauli | auto | 128 | 32768 | 1 | 15.104 | 18.326 | 0.82x | 14304825 | 1.00x |
| Pauli | auto | 128 | 32768 | 8 | 7.968 | 11.895 | 0.67x | 2754832 | 1.54x |
| Pauli | auto | 128 | 32768 | 64 | 11.322 | 14.473 | 0.78x | 283001 | 1.27x |
| Pauli | general | 64 | 4096 | 1 | 14.484 | 14.222 | 1.02x | 2304085 | 1.00x |
| Pauli | general | 64 | 4096 | 8 | 4.224 | 3.165 | 1.33x | 1294057 | 4.49x |
| Pauli | general | 64 | 4096 | 64 | 5.302 | 4.057 | 1.31x | 126213 | 3.51x |
| Pauli | general | 64 | 32768 | 1 | 108.310 | 120.338 | 0.90x | 2178394 | 1.00x |
| Pauli | general | 64 | 32768 | 8 | 25.140 | 22.486 | 1.12x | 1457239 | 5.35x |
| Pauli | general | 64 | 32768 | 64 | 18.944 | 21.736 | 0.87x | 188439 | 5.54x |
| Pauli | general | 128 | 4096 | 1 | 13.535 | 14.939 | 0.91x | 2193482 | 1.00x |
| Pauli | general | 128 | 4096 | 8 | 3.440 | 4.026 | 0.85x | 1017316 | 3.71x |
| Pauli | general | 128 | 4096 | 64 | 5.074 | 4.923 | 1.03x | 104003 | 3.03x |
| Pauli | general | 128 | 32768 | 1 | 112.448 | 118.670 | 0.95x | 2209020 | 1.00x |
| Pauli | general | 128 | 32768 | 8 | 28.465 | 27.160 | 1.05x | 1206486 | 4.37x |
| Pauli | general | 128 | 32768 | 64 | 19.398 | 18.647 | 1.04x | 219662 | 6.36x |
| Transfer | auto | 64 | 4096 | 1 | 19.726 | 23.643 | 0.83x | 1385950 | 1.00x |
| Transfer | auto | 64 | 4096 | 8 | 3.902 | 5.604 | 0.70x | 730856 | 4.22x |
| Transfer | auto | 64 | 4096 | 64 | 4.951 | 5.438 | 0.91x | 94144 | 4.35x |
| Transfer | auto | 64 | 32768 | 1 | 163.736 | 182.773 | 0.90x | 1434257 | 1.00x |
| Transfer | auto | 64 | 32768 | 8 | 31.637 | 32.072 | 0.99x | 1021691 | 5.70x |
| Transfer | auto | 64 | 32768 | 64 | 19.314 | 19.502 | 0.99x | 210030 | 9.37x |
| Transfer | auto | 128 | 4096 | 1 | 20.446 | 22.735 | 0.90x | 1441308 | 1.00x |
| Transfer | auto | 128 | 4096 | 8 | 4.339 | 4.348 | 1.00x | 942143 | 5.23x |
| Transfer | auto | 128 | 4096 | 64 | 5.149 | 4.905 | 1.05x | 104373 | 4.63x |
| Transfer | auto | 128 | 32768 | 1 | 168.656 | 190.801 | 0.88x | 1373912 | 1.00x |
| Transfer | auto | 128 | 32768 | 8 | 32.138 | 35.162 | 0.91x | 931905 | 5.43x |
| Transfer | auto | 128 | 32768 | 64 | 73.777 | 23.732 | 3.11x | 172592 | 8.04x |
| Weyl | auto | 64 | 4096 | 1 | 357.505 | 245.486 | 1.46x | 133482 | 1.00x |
| Weyl | auto | 64 | 4096 | 8 | 51.898 | 34.943 | 1.49x | 117219 | 7.03x |
| Weyl | auto | 64 | 4096 | 64 | 22.697 | 13.278 | 1.71x | 38559 | 18.49x |
| Weyl | auto | 64 | 32768 | 1 | 2968.866 | 1982.492 | 1.50x | 132230 | 1.00x |
| Weyl | auto | 64 | 32768 | 8 | 443.530 | 264.282 | 1.68x | 123989 | 7.50x |
| Weyl | auto | 64 | 32768 | 64 | 132.986 | 62.444 | 2.13x | 65594 | 31.75x |
| Weyl | auto | 128 | 4096 | 1 | 515.905 | 342.757 | 1.51x | 95601 | 1.00x |
| Weyl | auto | 128 | 4096 | 8 | 79.782 | 50.919 | 1.57x | 80442 | 6.73x |
| Weyl | auto | 128 | 4096 | 64 | 27.195 | 15.307 | 1.78x | 33448 | 22.39x |
| Weyl | auto | 128 | 32768 | 1 | 4228.734 | 2761.372 | 1.53x | 94933 | 1.00x |
| Weyl | auto | 128 | 32768 | 8 | 599.723 | 368.621 | 1.63x | 88893 | 7.49x |
| Weyl | auto | 128 | 32768 | 64 | 170.172 | 77.711 | 2.19x | 52708 | 35.53x |

## Fixed-input general action diagnostic

These calls use the same initial keys and first generator. They include the shared
arena. They do not replay changing coefficients or provide an exact additive
decomposition of propagation time.

| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dirac | auto | 64 | 4096 | 64 | 349.00 | 3.25 | 15.04x |
| Dirac | auto | 64 | 32768 | 64 | 349.00 | 3.25 | 14.97x |
| Dirac | auto | 128 | 4096 | 64 | 349.00 | 3.25 | 14.85x |
| Dirac | auto | 128 | 32768 | 64 | 349.00 | 3.25 | 15.30x |
| Majorana | auto | 64 | 4096 | 64 | 1.50 | 1.50 | 0.89x |
| Majorana | auto | 64 | 32768 | 64 | 1.50 | 1.50 | 0.84x |
| Majorana | auto | 128 | 4096 | 64 | 1.50 | 1.50 | 0.95x |
| Majorana | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 0.88x |
| Majorana | general | 64 | 4096 | 64 | 1.50 | 1.50 | 0.92x |
| Majorana | general | 64 | 32768 | 64 | 1.50 | 1.50 | 0.96x |
| Majorana | general | 128 | 4096 | 64 | 1.50 | 1.50 | 1.02x |
| Majorana | general | 128 | 32768 | 64 | 1.50 | 1.50 | 0.97x |
| Pauli | auto | 64 | 4096 | 64 | 1.50 | 1.50 | 1.20x |
| Pauli | auto | 64 | 32768 | 64 | 1.50 | 1.50 | 0.90x |
| Pauli | auto | 128 | 4096 | 64 | 1.50 | 1.50 | 0.87x |
| Pauli | auto | 128 | 32768 | 64 | 1.50 | 1.50 | 0.87x |
| Pauli | general | 64 | 4096 | 64 | 1.50 | 1.50 | 0.82x |
| Pauli | general | 64 | 32768 | 64 | 1.50 | 1.50 | 0.86x |
| Pauli | general | 128 | 4096 | 64 | 1.50 | 1.50 | 0.81x |
| Pauli | general | 128 | 32768 | 64 | 1.50 | 1.50 | 0.96x |
| Transfer | auto | 64 | 4096 | 64 | 2.00 | 2.00 | 1.02x |
| Transfer | auto | 64 | 32768 | 64 | 2.00 | 2.00 | 0.93x |
| Transfer | auto | 128 | 4096 | 64 | 2.00 | 2.00 | 0.84x |
| Transfer | auto | 128 | 32768 | 64 | 2.00 | 2.00 | 1.24x |
| Weyl | auto | 64 | 4096 | 64 | 19.00 | 3.25 | 1.43x |
| Weyl | auto | 64 | 32768 | 64 | 19.00 | 3.25 | 1.22x |
| Weyl | auto | 128 | 4096 | 64 | 19.00 | 3.25 | 1.34x |
| Weyl | auto | 128 | 32768 | 64 | 19.00 | 3.25 | 1.28x |

## Destination merge phase at 64 workers

All routed keys must already exist and all claim clocks must be zero.
These are single diagnostic clocks with logging outside the phase timers.

| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |
| --- | --- | --- | --- | --- | --- |
| Dirac | auto | 64 | 4096 | 504255 | 1.269 |
| Dirac | auto | 64 | 32768 | 2355625 | 2.174 |
| Dirac | auto | 128 | 4096 | 470965 | 1.359 |
| Dirac | auto | 128 | 32768 | 2249039 | 2.277 |
| Majorana | auto | 64 | 4096 | 536743 | 0.477 |
| Majorana | auto | 64 | 32768 | 2580382 | 0.794 |
| Majorana | auto | 128 | 4096 | 585321 | 0.437 |
| Majorana | auto | 128 | 32768 | 3040538 | 0.674 |
| Majorana | general | 64 | 4096 | 957994 | 0.267 |
| Majorana | general | 64 | 32768 | 2271656 | 0.902 |
| Majorana | general | 128 | 4096 | 844873 | 0.303 |
| Majorana | general | 128 | 32768 | 2719520 | 0.753 |
| Pauli | auto | 64 | 4096 | 389143 | 0.658 |
| Pauli | auto | 64 | 32768 | 361827 | 5.660 |
| Pauli | auto | 128 | 4096 | 598329 | 0.428 |
| Pauli | auto | 128 | 32768 | 2461965 | 0.832 |
| Pauli | general | 64 | 4096 | 910766 | 0.281 |
| Pauli | general | 64 | 32768 | 2818902 | 0.727 |
| Pauli | general | 128 | 4096 | 649571 | 0.394 |
| Pauli | general | 128 | 32768 | 2450696 | 0.836 |
| Transfer | auto | 64 | 4096 | 1222065 | 0.419 |
| Transfer | auto | 64 | 32768 | 4203289 | 0.974 |
| Transfer | auto | 128 | 4096 | 1439529 | 0.356 |
| Transfer | auto | 128 | 32768 | 4559825 | 0.898 |
| Weyl | auto | 64 | 4096 | 663627 | 1.398 |
| Weyl | auto | 64 | 32768 | 3431101 | 2.164 |
| Weyl | auto | 128 | 4096 | 613032 | 1.514 |
| Weyl | auto | 128 | 32768 | 3209941 | 2.313 |
