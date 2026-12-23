## propaq-propagation

This crate is the hash partition engine for Heisenberg propagation. It works in any operator basis. It generalizes the engine that propaq had at commit `62cb040c`. **This crate is not intended for direct use by end users.**

### Structure

The operator is a set of unique keys, each with one coefficient. A hash of the key selects one partition. Each partition has a flat key column, a flat coefficient column and a table from key to row. One worker at a time owns a partition.

A gate has three phases, and each phase is parallel over the partitions.

1. **Scatter.** Each partition reads its terms and puts new contributions into one outbox for each destination.
2. **Gather.** Each destination adds the contributions from all sources.
3. **Truncation.** Each partition applies the limits to the merged coefficients.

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
| Table with control bytes | SwissTable, through the `hashbrown` crate |
| Folded product in the hash | wyhash by Wang Yi |
| Number of partitions from the number of terms, limits on arrivals before insertion | New in this crate |

### Measurement

The example `scaling` runs a kicked Ising circuit and prints the time of each phase.

```sh
cargo run --release -p propaq-propagation --example scaling -- 5 6 4 3e-5 4
```
