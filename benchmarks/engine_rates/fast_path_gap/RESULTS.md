# Closing the general action gap

The [matched-work follow-up](../matched_work/README.md) now compares real actions
with validated arena and fixed-output replay controls on the same AMR allocation.

Pauli and Majorana have a structural advantage. Their Hermitian generators
square to the identity. A rotation can use a two-branch formula with an XOR
key update and a scalar phase. The engine can skip commuting rows and prepare
the trigonometric coefficients once per gate.

Dirac has nilpotent operators and contraction branches. The dimension-four
Weyl example has modular phase characters and a larger rotation expansion.
Neither algebra satisfies the binary rotation contract in general. Equal
logical update counts therefore do not imply equal algebra work.

## Selected outcome

The selected implementation improves both general actions on 64 physical cores
of one AMR node. Both paired campaigns used `amr-192`, an AMD EPYC 7H12 host.
Each row uses 14 warmed samples per version, 128-bit keys, 32768 terms,
complex128 and eight gates. Each run performs 262144 logical updates.

| Basis | Paired job | Baseline ms | Selected ms | Gain | Logical updates per worker-core-second |
| --- | --- | --- | --- | --- | --- |
| Dirac | 22780478 | 79.731 | 53.252 | 1.50x | 76917 |
| Weyl dimension four | 22780647 | 77.631 | 63.662 | 1.22x | 64339 |

The gap is smaller, but full throughput parity is not established. Destination
merge rates are comparable to Pauli and Majorana in this workload. General
action evaluation and the extra visited rows and contributions remain relevant.
The crossed control below did not reproduce the first campaign's Pauli slowdown.

## Implemented changes

- Reuse pure products and adjoints of gate-derived keys within each numeric
  action batch. The bounded memo owns values and clears before each batch.
  Coefficients are applied after lookup. Symbolic actions retain their path.
- Store short private arena keys and expansions inline. Public key storage,
  expansion output and callback ownership retain their existing contracts.
- Load the numeric gate angle once per nonempty action batch. Product and
  adjoint batches do not access the angle handle.
- Compile constant powers of 1, -1, i and -i with the existing periodic phase
  selection. Signed exponents include the signed 64-bit minimum.
- Reduce fixed positive bit strides with word masks. Count and any reductions
  do not need the selected bits packed into a new mask.
- Use the existing mask-and-shift bit permutation on Zen 1 and Zen 2. Other
  supported BMI2 targets retain their existing instruction selection.
- Replace the Dirac local product scan with exact bit-plane operations and
  retain the contraction subset expansion.
- Use packed commutation and weight for dimension-four Weyl strings.
  Retain the site-based product after the formula ablation showed a regression
  in the packed product. Other dimensions retain their site-based methods.

The changes retain the compiler descriptor factory, runtime constructor and
arena handle model. Private memo and buffer records use direct construction.
No new public basis capability, constructor hierarchy or dependency is needed.
Numeric intermediate compaction from the preceding campaign is retained.
Coefficient cutoff policies are unchanged.

## Full candidate paired measurement

Job `22780478` completed on `amr-192`, an AMD EPYC 7H12 node. It reserved
64 physical cores on one node. Baseline, final, final and baseline processes
ran with the same affinity. Each retained seven warmed samples. The pooled
medians below include all 14 samples per version.

This candidate includes packed Weyl multiplication. The selected implementation
removes it after the ablation below. The baseline includes the preceding numeric
compaction fix. Each run uses
128-bit keys, 32768 live terms and eight gates. There are 262144 logical
updates per run. Timings include native ingestion, propagation and expectation
readout. They exclude JIT compilation, Python conversion and diagnostics.
See the [checked paired tables](FINAL_PAIRED_RESULTS.md) for both automatic
and forced general dispatch, action diagnostics and merge phase rates.

| Basis | Baseline ms | Candidate ms | Gain | Logical updates per worker-core-second |
| --- | --- | --- | --- | --- |
| Pauli | 14.579 | 16.979 | 0.86x | 241235 |
| Majorana | 18.398 | 19.088 | 0.96x | 214587 |
| Dirac | 79.731 | 53.252 | 1.50x | 76917 |
| Weyl dimension four | 79.605 | 71.212 | 1.12x | 57518 |
| Synthetic transfer | 22.649 | 22.114 | 1.02x | 185221 |

These measurements demonstrate gains for Dirac and Weyl, not throughput parity.
Pauli is slower in this allocation. A crossed native/compiler experiment follows
to investigate that result. All versions passed matched logical work, term count
and expectation checks before comparison.

| Basis | Physical visits | Routed contributions | Destination merges per worker-core-second |
| --- | --- | --- | --- |
| Pauli | 131072 | 131072 | 2622047 |
| Majorana | 131072 | 131072 | 2242560 |
| Dirac | 262144 | 327680 | 2476467 |
| Weyl dimension four | 262144 | 475136 | 3043702 |

The merge rates overlap much more closely than the full logical update rates.
They do not show a Dirac or Weyl destination-store penalty in this workload.
They also do not prove equal store efficiency for every key distribution.
Pauli and Majorana skip half the input rows and route fewer contributions.
The fixed-input action diagnostic still takes more time for Dirac and Weyl.
Further work should separate gate expansion preparation from row evaluation,
then measure the remaining general ABI overhead against a precomputed action.
Equal full rates across these different algebra workloads are not established.

## Intermediate experiments

Each row below pools two processes per version from one AMR allocation.
Each process retained seven samples. All cases used 64 physical cores,
128-bit keys, 32768 terms, complex128 and eight gates. Baselines differ
between allocations, so compare versions within each row.

| Job | Candidate | Dirac baseline ms | Dirac candidate ms | Weyl baseline ms | Weyl candidate ms |
| --- | --- | --- | --- | --- | --- |
| 22774098 | Gate memo and angle preparation | 77.11 | 67.81 | 75.22 | 69.20 |
| 22774291 | Packed products with BMI2 | 77.39 | 62.39 | 75.40 | 90.74 |
| 22774402 | Packed products with target-aware permutations | 75.32 | 57.42 | 80.71 | 75.00 |
| 22780089 | Inline intermediate keys and expansions | 80.78 | 52.75 | 79.08 | 71.99 |

Packed products alone regressed Weyl on this CPU. In job `22774402`, the
packed BMI2 control took 95.60 ms for Weyl, compared with 75.00 ms for the
mask-and-shift candidate. This isolates target instruction selection within
one allocation. The selected policy also agrees with the measured Zen 2
instruction costs in the [PEXT reference](https://uops.info/html-instr/PEXT_R64_R64_R64.html)
and [PDEP reference](https://uops.info/html-instr/PDEP_R64_R64_R64.html).

The full candidate campaign also includes constant phase selection, general fixed-stride
reductions and packed Weyl commutation and weight. Its paired report is separate
from these intermediate measurements. Partial job `22773992` is excluded.

## Crossed native and compiler controls

Job `22780554` ran baseline, native-only, Python-only and full candidate versions
in forward and reverse order on `amr-192`. Each version retained 14 samples.
The native-only version uses the new arena with the original compiler and basis
sources. The Python-only version uses the original native binary with the new
compiler and basis sources. Each comparison checks matching work and hardware.

| Version | Pauli ms | Pauli process CPU ms | Dirac ms | Weyl ms |
| --- | --- | --- | --- | --- |
| Baseline | 18.32 | 187.53 | 80.56 | 78.71 |
| Native only | 15.22 | 182.77 | 58.83 | 66.03 |
| Python only | 18.89 | 185.34 | 67.15 | 86.93 |
| Full candidate | 17.31 | 189.47 | 52.90 | 72.65 |

The earlier Pauli slowdown did not repeat in this allocation. The native-only
Pauli process medians ranged from 11.56 to 16.30 ms while process CPU time
remained close to the other versions. These shared-node measurements do not
isolate a binary rotation regression or prove a binary rotation speedup.

The crossed result also shows that the complete packed Weyl candidate is slower
than native-only Weyl. A targeted formula ablation follows before selection of
the final Weyl source. Keep this regression visible rather than attributing all
candidate changes to the measured net gain.

Checked comparisons are available for [native only](CROSSED_NATIVE-ONLY_RESULTS.md),
[Python only](CROSSED_PYTHON-ONLY_RESULTS.md) and the
[full candidate](CROSSED_FINAL_RESULTS.md).

## Weyl formula selection

Job `22780647` compared five versions on the same AMR allocation in forward
and reverse order. Each version retained 14 samples. The baseline has the
preceding compaction fix. Every other version uses the same new native engine
and compiler. Only the Weyl formulas differ between those versions.

| Weyl formulas | Wall ms | Process CPU ms |
| --- | --- | --- |
| Baseline engine and original formulas | 77.631 | 3230.057 |
| Packed product, commutation and weight | 68.857 | 2843.816 |
| Packed product with original commutation and weight | 71.252 | 2875.271 |
| Original formulas with new engine and compiler | 63.495 | 2575.219 |
| Original product with packed commutation and weight | 63.662 | 2574.711 |

The final source retains the original product and packed commutation and weight.
The two fastest versions are indistinguishable within this timing variation.
No separate speed gain is claimed for packed commutation or weight. Packed
multiplication is removed because it consistently increased action cost here.
The final source also removes its unused helper. That helper was absent from
the measured reachable compiler IR. All reachable basis method ASTs match the
measured selected version.

The [selected Weyl report](WEYL_SELECTED_RESULTS.md) checks numerical work,
hardware and expectations against the baseline. It reports 1.22x full throughput
and 1.26x fixed-input action gains. Its destination merge rate is 2.98 million
merges per worker-core-second. The native engine, coefficient and cutoff
contracts are unchanged by this formula selection.

## Interpretation and limits

The headline rate remains logical term-gate updates per worker-core-second.
Final term count divided by time is unsuitable because it omits earlier gates.
The separate destination merge rate measures updates to existing destination
keys more closely. It does not include all algebra work. Compare both rates
with branch counts and matching key width, coefficient type and merge regime.

This campaign has a closed active key space, no noise and no coefficient cutoff.
It does not establish rates for growing expansions, pruning or symbolic work.
The fixed-input action diagnostic does not replay evolving coefficients and
cannot be subtracted from propagation time as an additive decomposition.

Changed basis definitions have different source hashes. Source-checked saved
artifacts require the matching basis definition. No hash check is relaxed.
Weyl remains the custom notebook basis rather than a new library export.

## Remaining optimization plan

1. Split gate-only expansion preparation from row evaluation in the compiler.
   Identify dependencies on the generator, angle and compile-time basis size.
   Retain prepared values for the batch with a lifetime distinct from row
   handles. Test alternating gates, angles, empty batches and symbolic dispatch.
2. Add synthetic controls with the measured visit, branch and destination-key
   signatures. Use them to bound shared arena and routing costs without the
   Dirac contractions or Weyl phase calculation. Keep full and phase rates
   separate rather than subtracting unrelated diagnostic clocks.
3. Repeat interleaved AMR measurements for growing expansions and coefficient
   cutoffs. Check exact results before speed. The current closed-space result
   does not establish those cases or full parity with binary rotations.

These are remaining steps rather than implemented features. This change removes
measured overhead but does not claim that the entire general action gap is closed.

See [verification](VERIFICATION.md) for correctness, tooling and architecture checks.
