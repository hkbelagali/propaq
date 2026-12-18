# Lindblad dynamics in the Pauli basis

This example evolves a driven, decaying two-level system in the Heisenberg picture.
The operator basis is $\{I,X,Y,Z\}$.
For multiple spins, use tensor products of these operators, including identity factors.
The Pauli algebra does not change when dissipation is introduced.

The example adds an amplitude-damping method to a Pauli subclass.
The existing frontend traces this method into xDSL and compiles it to LLVM.
The Rust backend applies the compiled rotations and expansion-valued noise channel.
Python composes the time steps and records observables.
All example implementation is in this directory.
No library source changes are needed.

## Model and conventions

The Hamiltonian and jump operator are

$$
H=\frac{\Omega}{2}X,\qquad L=|0\rangle\langle1|,\qquad \hbar=1.
$$

The density matrix obeys

$$
\dot\rho=-i[H,\rho]+\gamma\left(L\rho L^\dagger
-\frac12\{L^\dagger L,\rho\}\right).
$$

Here $\Omega$ is the drive angular frequency and $\gamma$ is the population decay rate.
Both are measured in inverse units of the chosen time unit.
The initial state is $|1\rangle$.
The ground state $|0\rangle$ has $Z=+1$.
The excited population is $(1-\langle Z\rangle)/2$.
This specifies the rate and state conventions without an ambiguous raising or lowering sign.

The master equation is the standard driven, decaying two-level model.
See the [Max Planck lecture notes, Chapter 2](https://mpl.mpg.de/fileadmin/user_upload/LectureNotes2019.pdf)
and the [adjoint Lindblad formulation](https://math.berkeley.edu/~linlin/qasc/live_notes_0315.pdf).

For a decay interval $h$, the probability is $p=1-e^{-\gamma h}$.
The exact adjoint channel acts as

$$
I\mapsto I,\qquad X\mapsto\sqrt{1-p}\,X,\qquad
Y\mapsto\sqrt{1-p}\,Y,\qquad Z\mapsto(1-p)Z+pI.
$$

Identity is necessary because amplitude damping mixes it with $Z$.
A scalar attenuation policy alone cannot express this channel.
The example uses the existing `Basis.noise` expansion interface through `BasisNoise`.
Its tensor-product implementation also supports independent decay on multiple qubits.
The driven simulation in this example explicitly uses one qubit.

## Time stepping

One step applies exact half-decay, exact drive rotation, and exact half-decay.
This symmetric Strang split approximates the continuous Lindblad generator with global error of order $\Delta t^2$.
Each substep is a physical channel, with no coefficient or weight truncation.
The observables $X$, $Y$, and $Z$ are propagated as complete expansions.
Readout always uses the unchanged initial state.
Repeated steps are valid here because the generator is time independent.

The basis uses propaq's local storage order I, X, Z, Y.
Recorded Bloch vectors and CSV columns use X, Y, Z order.
Hermitian Pauli coefficients use `float64`.
The independent density-matrix calculations use `complex128`.

## Run

Use the repository's supported Python environment with propaq, NumPy, SciPy, and pytest.
Plotting also requires Matplotlib, which is already declared in the project's examples dependencies.
From the repository root, run

```sh
python -m pytest examples/open_systems/test_lindblad.py -q
python -m examples.open_systems.lindblad_qubit
python -m examples.open_systems.plot_lindblad
```

The plotter reads saved results without importing propaq.
It can use a separate plotting environment.
The default calculation uses $\Delta t=0.02$ and final time 12.
To change these values, use `--dt` and `--time`.
For the convergence calculation, the final time must be a multiple of twice the requested time step.
Use `--output` for the simulation directory and `--input` for the plotter directory.

A minimal calculation is

```python
from examples.open_systems.lindblad_qubit import DrivenQubit, simulate

result = simulate(DrivenQubit(omega=2, gamma=0.4), dt=0.02, steps=600)
population = (1 - result.bloch[:, 2]) / 2
```

The recorded outputs are in `results/`.
They include CSV trajectories, `summary.json`, generated `basis.xdsl` and `basis.ll`,
and the [PNG plot](results/lindblad_dynamics.png), [SVG plot](results/lindblad_dynamics.svg), and [PDF plot](results/lindblad_dynamics.pdf).

## Validation and measured results

The native Heisenberg trajectories are checked against two independent calculations.
Dense Kraus updates evolve the density matrix with the same split channels.
A dense 4 by 4 Liouvillian exponential evolves the continuous master equation without splitting.
The first comparison checks implementation accuracy.
The second measures the time-discretization error.

The default run gives

| Check | Result |
| --- | --- |
| Maximum XYZ difference from split Kraus evolution | Less than 1.2e-14 |
| Undriven decay and closed-system reference errors | Less than 8e-15 |
| Driven case, gamma 0.4, continuous XYZ error | 4.176e-5 |
| Driven case, gamma 1.2, continuous XYZ error | 8.964e-5 |
| Observed convergence order | 2.00006 |
| Focused tests | 13 passed |

Each 600-step trajectory took about 0.40 to 0.42 seconds after warmup on `dev-amd24-h200` with one worker.
This clock includes Python step composition, conversions, and native readout.
It excludes compiler warmup, dense references, and plotting.
The first warmup took about 1.02 seconds.
These are example runtimes, not large-system performance measurements.

The tests disable Python basis action and noise callbacks after compilation and then propagate successfully.
This checks that the physical maps execute through the retained LLVM program and Rust engine.
The tests also check the coherent and decay limits, identity preservation, physical Bloch-vector bounds, invalid inputs, and convergence.

The architecture review retains ordinary validated dataclass construction and composition of existing propagators.
One example stepper owns two reusable propagators.
There is no need for a new factory or backend family.
This example demonstrates one canonical Lindblad model through existing finite channels.
It does not add a general continuous-time Liouvillian integrator to the library.

Ruff, formatting, mypy, the focused tests, and the complete example run pass.
The PNG plot was inspected, and the PDF and SVG artifacts were generated.
Formal STE validation was unavailable.
Authored prose and local links were checked against the project restrictions.
