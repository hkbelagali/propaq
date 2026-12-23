# Logging and profiling

Generally, the propagators either return an expectation value, or a backpropagated observable. However, this obscures what happened during the propagation, such as 
how many terms were removed, how long each gate took, and how many threads were busy at each point. 
propaq's [`Logger`][propaq._rust_core.Logger] records this information to a JSONL file, which is automatically parsed using [`LogParser`][propaq.log_parser.LogParser] for easy access to the events and their fields. The details of the API and events are described below.
## Enabling logging

```python
from propaq import Logger
from propaq.propagators import PauliPropagator

prop = PauliPropagator(
    truncation=...,
    logger=Logger("run.jsonl", log_every=10),
)

result = prop.expectation_value(observable, circuit)
```

`log_every` emits a gate record every *N* gate applications. Leave it at `1`
for short runs.

!!! note "Logger overwrites files"

    The [`Logger`][propaq._rust_core.Logger] overwrites the contents of the specified file.  

## Reading the log back

[`LogParser`][propaq.log_parser.LogParser] reads a log file into typed event lists.

```python
from propaq import LogParser

log = LogParser("run.jsonl")

print(len(log.gate_events), "gate events")
print(len(log.truncation_events), "truncation events")
```

It also exposes each field as a flat list, ready to plot without a
comprehension.

```python
import matplotlib.pyplot as plt

plt.plot(log.gate_indices, log.terms)
plt.xlabel("gate")
plt.ylabel("live terms")
```

## Execution order

The logger emits events in the order they occur. This means that any structural indices, such as layer/gate indices will be reversed in the logs, since we operate in the 
Heisenberg picture. The events are listed below. 

## The events

| Event | Emitted by | Tells you |
| --- | --- | --- |
| [`GateEvent`][propaq.log_parser.GateEvent] | all propagators | live term count (and, for surrogates, monomial count) as the circuit is applied, plus wall time for that gate |
| [`TruncationEvent`][propaq.log_parser.TruncationEvent] | numerical propagators | what each per-gate truncation pass discarded |
| [`SurrogateMergeEvent`][propaq.log_parser.SurrogateMergeEvent] | surrogate propagators | the surrogate's equivalent, keyed on monomials as well as terms |
| [`EnginePhasesEvent`][propaq.log_parser.EnginePhasesEvent] | all propagators | runtimes of each propagation phase/load balance statistics |

## What to look at

### Is the truncation too aggressive?

Look at [`TruncationEvent`][propaq.log_parser.TruncationEvent].

- `terms_before` / `terms_after` - the number of terms before the gate and after
  its truncation.
- `terms_gained` - the increase of the number of terms by the gate, before the
  truncation. It is zero if the number did not increase.
- `terms_discarded` - the number of terms that the truncation removed after the
  gate.
- `discarded_coeff_l1` - the sum of the coefficient magnitudes of the removed
  terms.
- `discarded_coeff_max` - the largest coefficient magnitude of a removed term. If
  it is near the coefficients that you keep, the cutoff is too aggressive.

!!! note "Term count semantics"

    The propagator first adds all contributions to a term. Then it compares the
    sum with the cutoff. Thus many small contributions to one term can keep the
    term. If the gate did not decrease the number of terms, `terms_after` is
    `terms_before + terms_gained - terms_discarded`.

    The surrogate build has [`SurrogateMergeEvent`][propaq.log_parser.SurrogateMergeEvent]
    as its equivalent. Its coefficients are symbolic, so the event has no
    coefficient magnitudes.

### Where is the time going?

Look at [`GateEvent.ms_per_gate`][propaq.log_parser.GateEvent] to find the point in the
circuit where cost takes off.

Then look at the closing [`EnginePhasesEvent`][propaq.log_parser.EnginePhasesEvent].

- `scatter_s` / `gather_s` - the split between applying gates and merging the
  terms that each partition receives. Truncation usually runs in the gather
  phase. `truncation_s` is the time of truncation that ran apart from it.
- `combined_s` - the time of the passes that gather one gate and scatter the next
  gate together. Long rotation circuits spend most of their time here. In a log
  that has gate events, the time of such a pass belongs to the first gate.
- `scatter_occupancy` / `gather_occupancy` / `combined_occupancy` - the fraction of the thread time
  that was busy in each phase. A low value shows that threads wait.
- `scatter_balance` / `gather_balance` / `combined_balance` - the mean busy time of the threads
  divided by the time of the busiest thread. A low value shows that the work is
  not divided equally. `scatter_busy_s`, `gather_busy_s` and
  `combined_busy_s` have the busy time of each thread.
- `partitions` / `largest_partition` - the number of partitions and the size of
  the largest one. Compare it with `terms / partitions`.
- `visited` - the number of terms that all gates read. Divide it by the total
  time to get the throughput of the run.

Surrogate builds record the same fields. They do not use combined passes.

## Progress bars

For interactive work, a `tqdm` bar over the gate loop reports the number of live terms and progress.

```python
PauliPropagator(progress_bar=True, progress_every=10)
```

`progress_every` sets the number of gates between ticks.
