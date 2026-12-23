## propaq-propagation

This crate is the hash partition engine for Heisenberg propagation. It works in any operator basis. It generalizes the engine that propaq had at commit `62cb040c`. **This crate is not intended for direct use by end users.**

### Structure

The operator is a set of unique keys, each with one coefficient. A hash of the key selects one partition. Each partition has a flat key column, a flat coefficient column and a table from key to row. One worker at a time owns a partition.

A gate has two parallel phases.

1. **Scatter.** Each partition reads its terms. A contribution to the key of its own row stays in the row. The other contributions go to one buffer for each source partition, in the order of their destinations.
2. **Gather.** Each destination adds the contributions from all sources and applies the limits to the merged coefficients. New keys use the rows of removed keys first.

If the run has a minimum number of terms, the limits are a separate phase, because they need the number of all terms.

If the next gate is a binary rotation, a thread applies it to a partition immediately after the gather phase of the present gate, while the data are in the cache. The contributions of the next gate go to a second set of buffers. This combined pass replaces the gather phase and the next scatter phase. The engine does not use it if the partition count must change, if the run has noise at that point or a minimum number of terms, or if a hook reads the operator after each gate.

The threads form a team for the length of a run. Between phases they wait actively, and after some milliseconds they sleep between checks. Each partition has a home thread. A thread does its own partitions first and then takes partitions from other threads.

Each thread keeps its buffers between gates. A column that grows gets new space from the memory pool of the current thread. Both rules prevent waits for the locks of the memory allocator.

The table has 32-bit slots and linear probing. A slot holds the row in its low bits and a part of the hash in the other bits. The gather phase does 32 searches at the same time and loads the necessary cache lines before it uses them.

### Changes from the earlier engine

| Earlier engine | This crate |
| --- | --- |
| Rust trait for Pauli and Majorana terms | `KeyAlgebra`, which gets batches of key words |
| Two output terms for each gate | A fast path for binary rotations, and a general action with any number of output terms |
| Real coefficients in numerical runs | `f64`, `f32`, `Complex64`, and other types through `Coeff` |
| Owned key objects in hash maps | Keys of 1 to 64 words in flat columns |
| Uniform noise, or Python noise that copies the operator | All resolved noise models, which run in place or as a general action |
| Merge at intervals | Merge after every gate |
| One partition for each thread | A number of partitions that depends only on the number of terms |

### Rules

- **Merged limits.** The engine first adds all contributions to a key. It then applies the limits. A new key that fails a limit does not enter the partition.
- **Floor.** The floor `min_terms` compares with the number of nonzero terms after the operation and before the limits. If the floor prevents the limits, the next active pass examines all terms.
- **Thread count.** The partitions and the order of all additions do not depend on the number of threads. The results are equal bit by bit. Policies with counters that depend on the call order are an exception.
- **Half turns.** A sine below 1e-9 counts as zero in a binary rotation.
- **Quarter turns.** Without the Clifford frame, a rotation by a quarter turn keeps the original key with a coefficient near 1e-17. A long Clifford circuit then needs a coefficient limit.
- **Clifford frame.** A basis can permit the engine to defer rotations by multiples of a quarter turn. The engine keeps them in a list and transforms each later generator through the list. It applies the list to the terms at the end, before a general action, or when the list has 1024 entries. Runs with noise or limits use the direct method.
- **Counter predicates.** A truncation predicate with a counter runs for each live term in each pass.

### Unsafe code

The crate has unsafe code in three functions. `prefetch` calls a processor instruction that does not change memory. `parity` calls code for the AVX2 and POPCNT instructions after a check of the processor. `Team` lets other threads use a function on the stack of the leader, and the leader waits for them before it continues.

### Load of the threads

`Options::measure_load` records the busy time of each thread, the sizes of the partitions, and the number of partitions that a thread took from another thread. The Python package sets it when a run writes a log.

### Limits

- Each gate reads every term, because the engine has no index from a gate to the terms that it changes.
- The outboxes keep their space between gates. They add to the memory of the columns and the tables.

### Origin of the ideas

| Idea | Origin |
| --- | --- |
| Partitions with one owner, outboxes, parallel exchange | propaq at commit `62cb040c` |
| Flat columns for keys and coefficients | propaq at commit `41a10d46` |
| Exchange as a radix partition step | Balkesen, Teubner, Alonso and Oezsu, *Main-Memory Hash Joins on Multi-Core CPUs*, ICDE 2013 |
| Clifford rotations moved past other rotations | Litinski, *A Game of Surface Codes*, Quantum 3, 128, 2019 |
| Buffer in the order of the destinations, filled by a counting sort | Manegold, Boncz and Kersten, *Optimizing Main-Memory Join on Modern Hardware*, IEEE TKDE 2002 |
| Searches in groups with prefetch | Chen, Ailamaki, Gibbons and Mowry, [*Improving Hash Join Performance through Prefetching*](https://www.pdl.cmu.edu/ftp/Database/icde04.pdf), ICDE 2004 |
| Linear probing and markers for removed slots | Knuth, *The Art of Computer Programming*, volume 3, section 6.4 |
| Part of the hash in the table | SwissTable |
| One pass for two gates | Wolf and Lam, *A Data Locality Optimizing Algorithm*, PLDI 1991 (temporal blocking) |
| Fork and join team | OpenMP |
| Active wait on separate cache lines | Mellor-Crummey and Scott, *Algorithms for Scalable Synchronization on Shared-Memory Multiprocessors*, ACM TOCS 1991 |
| Home thread for each partition, then work from other threads | Markatos and LeBlanc, *Using Processor Affinity in Loop Scheduling*, IEEE TPDS 1994 |
| New keys in the rows of removed keys, one pass for gather and limits | Standard techniques (free list, loop fusion) |
| Folded product in the hash | wyhash by Wang Yi |
| Number of partitions from the number of terms, limits on arrivals before insertion, smaller partitions for general actions, contributions that stay in their row | New in this crate |

### Measurement

The example `scaling` runs a kicked Ising circuit and prints the time of each phase.

```sh
cargo run --release -p propaq-propagation --example scaling -- 5 6 4 3e-5 0 4 binary
```
