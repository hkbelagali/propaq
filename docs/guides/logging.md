# Logging and profiling

propaq offers the `Logger` and `LogParser` classes, which facilitate recording and analyzing propagation events during a run. This ranges from truncation statistics, gate timings, merge operations, and engine profiling. The file format is JSONL, designed to be compatible with language-agnostic tools for processing.

## Record a run

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from propaq import Circuit, Expansion, Logger, LogParser, Pauli, Propagator, Rotation

with TemporaryDirectory() as directory:
    path = Path(directory) / "run.jsonl"
    circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.3)])
    observable = Expansion({Pauli(2, n_units=1): 1.0})
    prop = Propagator(basis=Pauli, logger=Logger(str(path), log_every=1),
                      n_threads=1, pin_threads=False)
    result = prop.expectation_value(observable, circuit)
    log = LogParser(str(path))
    print(len(log.gate_events), "gate events")
    print(len(log.truncation_events), "truncation events")
    print(log.engine_phases_events)
    assert log.gate_events
    assert log.engine_phases_events
```

`log_every` selects the interval between gate records. propaq's logs report the gate index, which 
will be in reverse (since Heisenberg propagation traverses gates in reverse circuit order).

## Event types

| Event | Information |
| --- | --- |
| `GateEvent` | Live term count and gate wall time |
| `TruncationEvent` | Counts and coefficient magnitudes removed by numerical pruning |
| `SurrogateMergeEvent` | Symbolic term and monomial counts during surrogate merging |
| `EnginePhasesEvent` | Phase timings, worker occupancy, and partition statistics |

## Check truncation

- `terms_before` and `terms_after` describe the term counts around the pass.
- `terms_gained` records a positive increase before pruning.
- `terms_discarded` records removals by pruning. Merging or cancellation can
  also reduce the count, so it's not simply the difference between `terms_before` and `terms_after`.
- `discarded_coeff_l1` sums discarded coefficient magnitudes. This upper bounds the 
total operator error, but is often a pessimistic estimate of the true error.
- `discarded_coeff_max` gives their maximum. 

Information about engine performance is mostly for internal diagnostics and development. 

## Progress bars

```python
progress_prop = Propagator(basis=Pauli, progress_bar=True, progress_every=10)
```

`progress_every` sets the gate interval for progress updates.
