# Benchmarks

In this section, we benchmark propaq 0.2.0 against other propagation packages and its previous versions. We first define the problems and the hardware, and then
show the results.

## Problems

Each benchmark propagates an observable backward through a circuit and contracts the result with
a reference state. We use two spin models, a lattice model of fermions, and a chemistry ansatz.
This allows us to test both the Pauli and the Majorana basis.

| Problem | Circuit | Observable |
| --- | --- | --- |
| Ising | Trotter steps with $dt = 0.1$ of $H = -\sum_{\langle i,j \rangle} Z_i Z_j - 0.5 \sum_i X_i$ on an open grid of 6 by 6 or 10 by 10 qubits | $Z$ on a central qubit |
| Kicked Ising | 127 qubits on a heavy-hexagonal lattice, with $X$ rotations by 0.6 and $ZZ$ rotations by $-\pi/2$ | $Z$ on qubit 62 |
| Hubbard | Trotter steps with $dt = 0.1$ on an open grid of 3 by 3 or 6 by 6 sites, with $t = 1$ and $U = 2$, in the Majorana basis | $1 - 2n$ on the last site |
| Cluster Jastrow | One layer of orbital rotations and density interactions on 8 spatial orbitals, with random angles, in the Majorana basis | Density correlation of the two frontier orbitals |

The first three problems have small cases and large cases. The large cases have 72 to 127 qubits or orbitals
and between 26-126 million terms.

### Weight limit

To compare the versions of propaq, we want each version to do the same work. For this purpose, we
use a weight limit without a coefficient cutoff. By using truncation, the different versions 
have (roughly) the same number of terms, so differences in runtime primarily come from implementation details.

| Case | Steps | Weight limit |
| --- | ---: | ---: |
| Ising, 100 qubits | 8 | 6 |
| Hubbard, 72 orbitals | 5 | 6 |
| Kicked Ising, 127 qubits | 7 | 7 |
| Ising, 36 qubits | 6 | 6 |
| Hubbard, 18 orbitals | 4 | 6 |
| Kicked Ising, 127 qubits, with and without noise | 6 | 6 |
| Cluster Jastrow | 1 | 8 |
| Hybrid contraction, Ising | 6 | 4 |

The kicked Ising cases in this table use $ZZ$ rotations by $-1.2$. This is necessary because
version 0.1.2 applies the weight limit at different points for Clifford angles. The noise is
uniform damping with a rate of 0.01 after each layer of equal gates. The hybrid case contracts
the propagated terms with a random matrix product state of bond dimension 16.

### Coefficient cutoff

In practice, a coefficient cutoff is the more common choice. It removes the terms with a
coefficient below the selected magnitude. The table shows the large cases.

| Case | Steps | Coefficient cutoff |
| --- | ---: | ---: |
| Ising, 100 qubits | 20 | $10^{-6}$ |
| Ising, 100 qubits | 30 | $10^{-5}$ |
| Hubbard, 72 orbitals | 10 | $10^{-6}$ |
| Hubbard, 72 orbitals | 20 | $10^{-5}$ |
| Kicked Ising, 127 qubits | 20 | $10^{-5}$ |

The largest case is the kicked Ising circuit with 20 steps and a cutoff of $10^{-6}$. The small
cases use a cutoff of $10^{-6}$ for the Ising and Hubbard models, and $10^{-4}$ for the kicked
Ising model.

## Hardware and software

All benchmarks run on the same CPU model with 64 threads.

| Item | Value |
| --- | --- |
| CPU | AMD EPYC 9654, two sockets with 96 cores each |
| Node use | Exclusive, with the threads on cores 0 to 63 of the first socket |
| Rust | 1.100.0, release profile with fat link-time optimization, `target-cpu=znver4` |
| C++ | GCC 14.3.0 for monoprop and GCC 13.3.0 for pyrauli, `-O3 -march=znver4` |
| Python | 3.12.3 |
| Julia | 1.11.3 |

All propaq versions use the same compiler and flags. The [benchmark folder](https://github.com/hkbelagali/propaq/tree/main/benchmarks) contains the
scripts, the raw records, and the full measurement method.

## Comparison with other packages

We compare propaq with five packages for Pauli and Majorana propagation. Not all packages support
both bases, so each package runs the problems that it supports.

| Package | Version | Threads | Problems |
| --- | --- | ---: | --- |
| propaq | 0.2.0 | 64 | All |
| [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl) | 0.10.0 | 64 | Ising, kicked Ising |
| [MajoranaPropagation.jl](https://github.com/SparqleSim/MajoranaPropagation.jl) | 0.4.1 | 64 | Hubbard |
| [monoprop](https://pypi.org/project/monoprop/) | 0.10.0 | 64 | All |
| [pyrauli](https://pypi.org/project/pyrauli/) | 0.9.1 | 64 | Ising, kicked Ising |
| [pauli-prop](https://pypi.org/project/pauli-prop/) | 0.2.1 | 1 | Ising, kicked Ising |

pauli-prop uses only one thread, so we do not run it for the large cases. pyrauli uses 32-bit
coefficients, and all other packages use 64-bit coefficients.

We build the circuit and the observable in the format of each package before the clock starts. The
time then covers the propagation and the expectation value, including all memory that the package
allocates. 

**We do not consider optional performance modules in these benchmarks. If a package has such a
module, enabling it is likely to improve the performance.**

We run the packages as follows:

- **propaq** uses `expectation_value` with one gate in each layer.
- **PauliPropagation.jl** uses a `MultiPauliSum` and `propagate!`, without the optional
  `Performance` module.
- **MajoranaPropagation.jl** uses a `VectorMajoranaSum`. 
- **monoprop** uses `propagate`, which does not store the evolution graph.
- **pyrauli** uses its parallel runtime and native Pauli rotations.
- **pauli-prop** uses `propagate_through_rotation_gates`.

### Time against circuit depth

As the circuit becomes deeper, non-Clifford rotations split the terms and the operator grows. To
see how each package handles this growth, we increase the number of steps at a fixed cutoff.
These are the small cases, with 36 qubits for the Ising model, 127 qubits for the kicked Ising
model, and 18 orbitals for the Hubbard model. For the kicked Ising model, we use $X$ rotations by
$3\pi/16$, because [exact values](https://arxiv.org/abs/2612.39638) are known for this angle.

![Time of each package against the number of steps](assets/benchmarks/packages-time-light.svg#only-light){ .pq-plot }
![Time of each package against the number of steps](assets/benchmarks/packages-time-dark.svg#only-dark){ .pq-plot }


Note that different packages store largely different numbers of terms for the same problem (see below). For the kicked Ising
model, we therefore also report the absolute error in an inset.
The tables show the time and the number of final terms.

=== "Ising"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:ising"

    </div>

=== "Kicked Ising"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:kicked-ising"

    </div>

=== "Hubbard"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:hubbard"

    </div>

### Large cases

Next, we compare the packages on the large cases with a coefficient cutoff. The table shows the
time and the number of final terms.

<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:large-packages"

</div>

The numbers of terms differ because the packages apply the cutoff at different points.

### Largest case

To test the limits of a single node, we run the kicked Ising circuit with 20 steps and a cutoff
of $10^{-6}$. The propagated operator has 2,883,864,905 terms. propaq takes 27.2 minutes and
uses 286 GiB of memory.

### Accuracy of kicked Ising

 We use the
[exact values](https://arxiv.org/abs/2612.39638) again to see how the error of propaq changes with
the cutoff. They are known up to 10 steps, for $X$ rotations by $3\pi/16$.

<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:accuracy"

</div>

The error generally decreases with the cutoff, but it does not decrease in every step. At 20
steps, the circuit has not converged. The value is 0.602 at a cutoff of $10^{-5}$ and 0.722 at
$10^{-6}$. 

## Performance over versions

In this section, we run the same problems with each version of propaq from 0.1.2 to 0.2.0.

### Propagation with a weight limit

With a weight limit, all versions give the same value. They also keep the same
number of terms.

![Time of three large cases with a weight limit for each propaq version](assets/benchmarks/versions-time-light.svg#only-light){ .pq-plot }
![Time of three large cases with a weight limit for each propaq version](assets/benchmarks/versions-time-dark.svg#only-dark){ .pq-plot }


<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:large-equal"

</div>

??? note "Final terms of each case"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:large-equal-terms"

    </div>

??? note "Small cases"

    ![Time of six small cases with a weight limit for each propaq version](assets/benchmarks/versions-small-light.svg#only-light){ .pq-plot }
    ![Time of six small cases with a weight limit for each propaq version](assets/benchmarks/versions-small-dark.svg#only-dark){ .pq-plot }

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:equal"

    </div>

    The table shows the final terms.

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:equal-terms"

    </div>

### Propagation with a coefficient cutoff

With a coefficient cutoff, the versions do different amounts of work. Versions 0.1.2 and 0.2.0
apply the cutoff after they merge equal terms. Versions 0.1.3 to 0.1.8 apply it to each new
contribution before the merge, so they keep more terms for the same cutoff. To illustrate this,
the lower row of the figure shows the number of final terms.

![Time and final terms of three large cases with a coefficient cutoff](assets/benchmarks/versions-cutoff-light.svg#only-light){ .pq-plot }
![Time and final terms of three large cases with a coefficient cutoff](assets/benchmarks/versions-cutoff-dark.svg#only-dark){ .pq-plot }

The effect is the largest for the kicked Ising model, where version 0.2.0 keeps 5.5 times fewer
terms than version 0.1.8 and takes half of the time.

<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:large-cutoff"

</div>

??? note "Final terms of each case"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:large-cutoff-terms"

    </div>

??? note "Small cases"

    Version 0.2.0 is faster than version 0.1.8 for the Ising and Hubbard models, and 1.3 times
    slower for the kicked Ising model.

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:cutoff"

    </div>

    The table shows the final terms.

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:cutoff-terms"

    </div>

### Threads

The Rust backend distributes partitions of the terms among worker threads. To see how well this
scales, we run the Ising model on 36 qubits with 5 steps and a weight limit of 6, and we increase
the number of threads. The dotted line shows ideal scaling from the time of version 0.2.0 with
one thread.

![Time against the number of threads for three versions](assets/benchmarks/threads-light.svg#only-light){ .pq-plot }
![Time against the number of threads for three versions](assets/benchmarks/threads-dark.svg#only-dark){ .pq-plot }

Version 0.2.0 stays close to ideal scaling up to 8 threads. With 64 threads, it is 27 times
faster than with one thread.

### Memory

We also record the peak memory of the whole Python process for the large cases with a weight
limit.

![Peak memory of three large cases with a weight limit for each propaq version](assets/benchmarks/versions-memory-light.svg#only-light){ .pq-plot }
![Peak memory of three large cases with a weight limit for each propaq version](assets/benchmarks/versions-memory-dark.svg#only-dark){ .pq-plot }

### Surrogates

A surrogate model propagates an observable once with symbolic angles, and then evaluates the
result for many parameter values. We thus measure the build and the evaluation separately. The
model has 3 Ising steps, a weight limit of 4, and one parameter for each gate type. We evaluate
it at 256 parameter points.

![Time of the surrogate build and evaluation for each propaq version](assets/benchmarks/versions-surrogate-light.svg#only-light){ .pq-plot }
![Time of the surrogate build and evaluation for each propaq version](assets/benchmarks/versions-surrogate-dark.svg#only-dark){ .pq-plot }


<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:surrogate"

</div>

### First call

In version 0.2.0, propaq compiles the basis during its first use. The first call thus takes
longer than the later calls. The table shows this cost.

<div class="pq-results" markdown>

--8<-- "benchmarks/results/tables.md:first"

</div>

## Rust benchmarks

The benchmarks above include the Python frontend. To measure the Rust backend directly, we use
[Criterion](https://docs.rs/criterion).

### Engine over versions

We run three cases on the propagation engine of each version. The first two cases apply 32
rotations to a closed set of Pauli strings, so each contribution merges with a term that exists.
The third case starts from one term and grows to 11,759,103 terms. The dotted line is the time
with one thread divided by 64, which is ideal scaling to 64 threads.

![Criterion times of the engine at 1 and 64 threads for each propaq version](assets/benchmarks/rust-engine-light.svg#only-light){ .pq-plot }
![Criterion times of the engine at 1 and 64 threads for each propaq version](assets/benchmarks/rust-engine-dark.svg#only-dark){ .pq-plot }

??? note "All benchmarks that exist in more than one version"

    The number at the end of an engine benchmark is the number of threads.

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:rust-series"

    </div>

### Components of version 0.2.0

We also measure the components of the Rust backend with one thread. 

??? note "All components"

    <div class="pq-results" markdown>

    --8<-- "benchmarks/results/tables.md:rust-components"

    </div>
