# Golden reference data

`baseline_rust_codegen.json` stores results from the legacy Rust-generated compiler.
`baseline_v0.1.8.json` stores results from the native ProPauli 0.1.8 engine.
Both files are archives. They keep the cutoff behavior of their source versions.
Do not use their fixed term counts as the current rotation policy oracle.

`test_golden.py` checks the current binary rotation cutoff policy against an
independent Python pair model. It checks Pauli and Majorana actions, cutoff
branches, weight admission, noise, and multiple seeded gates.
`test_golden_mt.py` checks exact live term counts and below-cutoff term counts
across one and four threads on the larger reference workloads. It also checks
that both runs produce the same expectation value within the existing strict
tolerance.

Use `generate_golden.py` with a new path to record outputs from the active
runtime. The script rejects both archive filenames.
