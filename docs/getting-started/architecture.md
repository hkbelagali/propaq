# Architecture and object model

Propaq has a Python frontend, a compiler for built-in and custom operator bases, and a Rust backend for 
multithreaded Heisenberg propagation. The compiler is written in Python (xDSL) and generates LLVM code for the backend. This allows users to define custom operator bases through the convenience of Python, and 
the backend executes the resulting code as compiled native functions.

In this section, we describe the frontend, compiler structure, and Rust backend for propaq. 

## Frontend objects
The frontend naturally handles circuits, gates, operator bases, and observables for any basis using the 
`Circuit`, `Rotation`, `Basis`, and `Expansion` classes. For convenience, parsers have been developed 
for Pauli and Majorana propagation respectively, allowing inputs from Qiskit, Cirq, ffsim, and OpenFermion.

For symbolic propagation, the frontend uses `Parameter` objects to represent symbolic angles in circuits. 

### Numerical propagation

<div class="pq-architecture-diagram" markdown="1" tabindex="0" role="region" aria-label="Scrollable numerical frontend diagram">

```mermaid
flowchart TB
    QC["Qiskit / Cirq circuits"] --> C["Circuit and Rotation<br/>PauliCircuit / MajoranaCircuit"]
    OP["SparsePauliOp<br/>Fermionic operators"] --> TS["Basis terms and Expansion<br/>PauliString / MajoranaMonomial<br/>PauliTermSum / MajoranaTermSum"]
    C --> P["Propagator<br/>Named wrappers<br/>PauliPropagator / MajoranaPropagator"]
    TS --> P
    SET["NoiseModel / CompiledNoise / BasisNoise<br/>Truncator pipeline / CompiledTruncator<br/>Logger"] --> P
    P --> RT["Shared compiled Rust runtime<br/>Uses xDSL and LLVM basis functions"]
    RT --> R["PropagationResult<br/>expectation_value and diagnostics"]
    RT --> E["Propagated Expansion<br/>or named TermSum"]
```

</div>

### Symbolic propagation

<div class="pq-architecture-diagram" markdown="1" tabindex="0" role="region" aria-label="Scrollable symbolic frontend diagram">

```mermaid
flowchart TB
    QC["Parameterized Qiskit / Cirq circuits"] --> SC["Circuit and Parameter angles<br/>SurrogatePauliCircuit<br/>SurrogateMajoranaCircuit"]
    TS["The same observable types<br/>Basis terms / Expansion<br/>PauliTermSum / MajoranaTermSum"] --> SP
    SC --> SP["SurrogatePropagator<br/>Named wrappers<br/>PauliSurrogatePropagator<br/>MajoranaSurrogatePropagator"]
    SET["Noise policies<br/>Surrogate truncation policies<br/>Logger"] --> SP
    SP --> RT["Shared compiled Rust runtime<br/>Uses xDSL and LLVM symbolic actions"]
    RT --> M["SurrogateModel<br/>PauliSurrogateModel / MajoranaSurrogateModel<br/>evaluate / evaluate_batch / save"]
```

</div>

## Basis compiler

All operator bases in propaq (whether built-in or user-defined) are written in Python and compiled to LLVM code for efficient execution. All of these bases subclass the `Basis` abstract class, 
which specifies the required Python algebra methods. propaq will validate these methods, lower them to an xDSL IR, and generate LLVM code for efficient execution.

The LLVM function pointers are then used by the Rust backend to perform Heisenberg propagation in that basis efficiently. We chose this architecture to allow flexible definition of new operator bases in Python without incurring significant runtime overhead that would otherwise arise from crossing the Python-Rust boundary repeatedly.

The compiler also handles the compilation of custom noise and truncation policies. They are similarly validated through xDSL and routed into the Rust backend. The frontend objects and compiled functions meet in the Rust backend and are utilized during the propagation process.

<div class="pq-architecture-diagram" markdown="1" tabindex="0" role="region" aria-label="Scrollable compiler and runtime diagram">

```mermaid
flowchart TB
    BI["Built-in Basis subclasses<br/>Pauli / Majorana / Dirac / Weyl"]
    UB["User-defined Basis subclass<br/>The same algebra method contract"]
    CP["Custom policy definitions<br/>CompiledNoise / CompiledTruncator"]

    BI --> BF["Basis frontend<br/>Validate Python algebra methods"]
    UB --> BF
    CP --> PF["Policy frontend<br/>Validate policy methods and fields"]

    BF --> XD["xDSL<br/>Verified intermediate representation<br/>Analysis and lowering passes"]
    PF --> XD
    XD --> LL["LLVM through llvmlite<br/>System-size specialization<br/>Native code generation"]
    LL --> FN["Compiled functions<br/>Actions / weights / overlaps / policies"]

    FE["Frontend propagators<br/>Circuit / Expansion / reference state<br/>Noise / truncation / Logger"]
    FE -->|packed run data and settings| PY["Python to Rust boundary<br/>propaq._rust_core through PyO3"]
    FN -->|function addresses and layout metadata| PY
    PY --> RUST["Shared Rust runtime<br/>Term storage and parallel routing<br/>Gate traversal / branching / merging<br/>Noise / truncation / readout"]
    RUST --> OUT["Numerical results or symbolic models<br/>Returned through the Python interface"]
```

</div>

Running `Basis.compile()` will prepare a cached module for the basis and compilation options. Otherwise, 
the basis will automatically be compiled during its first use.

## Parallelized Rust backend

For efficient parallelization, the space of terms is divided into hash-based partitions. These partitions are distributed among worker threads, with `rayon` being utilized to balance the workload dynamically among available threads. Since each partition will generally produce contributions for multiple destination partitions, outboxes are used to temporarily store these contributions before they are merged into their respective destination partitions.

To illustrate this process, consider the diagram below showing the scatter of contributions from source partitions into outboxes, followed by the gathering and merging into destination partitions.

<div class="pq-architecture-diagram" markdown="1" tabindex="0" role="region" aria-label="Scrollable partition and outbox routing diagram">

```mermaid
flowchart LR
    subgraph scatter["1 Scatter"]
        P0["Partition 0"]
        P1["Partition 1"]
        P2["Partition 2"]
        P3["Partition 3"]
    end

    subgraph buffers["2 Source outboxes"]
        O0["Outbox 0<br/>to P0 - key A<br/>to P1 - key B"]
        O1["Outbox 1<br/>to P2 - key C<br/>to P3 - key D"]
        O2["Outbox 2<br/>to P0 - key A<br/>to P2 - key C"]
        O3["Outbox 3<br/>to P1 - key B<br/>to P3 - key D"]
    end

    subgraph gather["3 Gather and merge"]
        D0["Partition 0<br/>Merge key A contributions"]
        D1["Partition 1<br/>Merge key B contributions"]
        D2["Partition 2<br/>Merge key C contributions"]
        D3["Partition 3<br/>Merge key D contributions"]
    end

    P0 --> O0
    P1 --> O1
    P2 --> O2
    P3 --> O3

    O0 -->|A| D0
    O0 -->|B| D1
    O1 -->|C| D2
    O1 -->|D| D3
    O2 -->|A| D0
    O2 -->|C| D2
    O3 -->|B| D1
    O3 -->|D| D3
```

</div>

1. Each source task applies the compiled basis action to its terms.
   A contribution with the source row's key can update that row directly.
   Other keys enter the source outbox, even when their destination is the same partition.
2. The source task groups its outbox by the owner of each emitted key.
   All source tasks finish before destination tasks read those outboxes.
   The arrows represent direct reads of the corresponding destination ranges.
3. Each destination reads the source outboxes in partition order and adds coefficients with equal keys.
   For example, both contributions labeled `A` reach partition 0 and merge there.
   Local truncation limits can run after the merge in the same destination task.
   Limits that need a global term count use an additional coordinated pass.

### Commutation flags

A rotation changes only the terms that do not commute with its generator. The engine divides the circuit into blocks of 16 gates. For each term, it stores one bit for each gate of the current block. This bit is a commutation flag, and it shows if the gate changes the term. A gate reads the flags of all terms, and then reads the keys of only the terms that it changes. This decreases the memory traffic of large operators.

The engine reads all keys in these conditions:

- The gates of the previous block changed more than one quarter of the terms that they read.
- A gate in the block is not a rotation with a commutation mask.
- The run uses the Clifford frame.

## Numerical and symbolic execution

Numerical propagation evaluates basis actions with numerical gate angles.
The Rust engine traverses circuit layers backward, emits branches, merges equal terms, and applies the selected policies.
Readout combines the propagated coefficients with basis overlaps for the reference state.

Symbolic propagation uses the compiled symbolic basis actions to construct a scalar tape in the native runtime.
The resulting model evaluates that tape for supplied parameter values.
It does not repeat circuit propagation for every evaluation.
Both execution modes use the shared basis definitions and native term processing.

## Continue

- [Define your own basis](../guides/custom-basis.md) explains the algebra methods and compilation contract.
- [Compiled policies](../guides/compiled-policies.md) explains custom noise and truncation rules.
- [Surrogate models](../guides/surrogate.md) explains symbolic circuits and model evaluation.
- [Bases](../reference/bases.md), [propagators](../reference/propagators.md), and [compiler](../reference/compiler.md) document the public interfaces.
