# Full interacting trajectory checkpoint status

This is a snapshot of committed checkpoints. Refresh it with the status command.
A saved running status does not prove that its Slurm allocation is still active.
Partial gates do not represent an additional completed physical time point.

| U/t | Saved status | Completed time | Target time | Partial gates | Current terms | Peak RSS GiB | Last absolute error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | running | 1.100 | 12.000 | 36/360 | 9162999 | 20.686 | 0.0222871 |
| full-u1-eps1e-3 | no checkpoint yet | | | | | | |

The calculation uses direct 72-mode Dirac propagation of the total doublon
observable on the full 6 x 6 periodic lattice. There is no Gaussian factorization.
Both spin weights are bounded by two. The coefficient cutoff is 0.001.
The reference is a 396900-state fixed-spin simulation of the identical Trotter gates.
The error column measures coefficient-truncation error against that reference.
It does not include the difference between Trotter and continuous-time dynamics.

Scalar results are saved in progress.json when operator checkpoint writes are disabled.
Those scalar results do not contain a resumable operator state.
Earlier operator checkpoints remain at their original saved gate boundaries.
