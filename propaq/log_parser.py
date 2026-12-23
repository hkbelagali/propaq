"""
Parser for JSONL log files produced by the Logger class.

Propagation uses the Heisenberg picture, so the engine walks the circuit
from the last gate to the first. Gate indices follow this execution order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class GateEvent:
    """Class representing a logged gate application event."""

    gate_idx: int
    """Index of the gate in engine execution order, starting from 0. """
    layer_idx: int
    """Index of the layer in engine execution order, starting from 0. """
    terms: int
    """Live term count after this gate."""
    ms_per_gate: float
    """Wall time (ms) to apply this gate."""
    qiskit_gate_idx: int | None
    """Index of the originating Qiskit gate, or None for non-Qiskit circuits
    or old log files. """
    monomials: int | None
    """Live monomial count (surrogate propagators only), or None for numerical propagators."""


@dataclass
class TruncationEvent:
    """Class representing a logged truncation event (numerical propagators only).

    See `SurrogateMergeEvent` for the surrogate propagators' equivalent.
    """

    gate_idx: int
    """Index of the gate at which truncation was triggered, in engine execution order. """
    layer_idx: int
    """Index of the layer at which truncation was triggered, in engine execution order. """
    trigger: str
    """Always "emit". The numerical propagators apply the limits after each gate."""
    terms_before: int
    """Deduplicated term count before truncation."""
    terms_after: int
    """Term count after truncation."""
    terms_gained: int
    """Increase of the number of terms by this gate, before the truncation."""
    terms_discarded: int
    """Terms that the truncation removed after this gate."""
    discarded_coeff_l1: float
    """Sum of |coeff| discarded this gate"""
    discarded_coeff_max: float
    """Largest |coeff| discarded this gate."""
    weight_cutoff: int | None
    """Weight cutoff used for truncation, if applicable."""
    coeff_cutoff: float
    """Coefficient cutoff used for truncation, if applicable."""
    elapsed_ms: float
    """Wall time (ms) for the full gate application"""
    qiskit_gate_idx: int | None
    """Index of the originating Qiskit gate at time of truncation, or None
    for non-Qiskit circuits. """


@dataclass
class SurrogateMergeEvent:
    """
    Class representing a logged surrogate merge/truncation event.
    """

    gate_idx: int
    """Index of the gate at which the merge was triggered, in engine execution order. """
    layer_idx: int
    """Index of the layer at which the merge was triggered, in engine execution order. """
    trigger: str
    """Always "emit". The surrogate build runs a truncation pass after every
    gate rather than via a periodic threshold-triggered merge."""
    terms_before: int
    """Deduplicated term count before truncation."""
    terms_after: int
    """Term count after truncation."""
    terms_discarded: int
    """`terms_before - terms_after`. See the class docstring. Unlike
    `TruncationEvent.terms_discarded`, this is a literal count difference,
    not a declined-branch count."""
    monomials_before: int
    """Exact total monomial count across all live coefficients before truncation."""
    monomials_after: int
    """Exact total monomial count across all live coefficients after truncation."""
    monomials_discarded: int
    """Number of monomials discarded."""
    frequency: int | None
    """`FrequencyTruncator` cutoff used, if applicable."""
    weight: int | None
    """`WeightTruncator` cutoff used, if applicable."""
    coefficient: float | None
    """`CoefficientTruncator` cutoff used, if applicable."""
    elapsed_ms: float
    """Wall time (ms) for the truncation pass alone (gate application timing
    is reported separately, on the corresponding `GateEvent.ms_per_gate`)."""
    qiskit_gate_idx: int | None
    """Index of the originating Qiskit gate at time of the merge, or None
    for non-Qiskit circuits. """


@dataclass
class EnginePhasesEvent:
    """
    Class representing the closing per-run summary of the propagation engine.

    Surrogate builds do not record the fields that have a default value.
    """

    workers: int
    """Number of worker threads."""
    partitions: int
    """Number of partitions of the operator at the end of the run."""
    terms: int
    """Live terms at the end of the run."""
    visited: int
    """Terms that each gate read, summed over all gates."""
    scatter_s: float
    """Wall seconds in which the threads apply a gate and emit new terms."""
    gather_s: float
    """Wall seconds in which each partition merges the terms that it receives."""
    truncation_s: float
    """Wall seconds of truncation that ran apart from the gather phase."""
    noise_s: float
    """Wall seconds spent on noise."""
    resize_s: float
    """Wall seconds spent to split or join partitions."""
    frame_s: float
    """Wall seconds spent to apply deferred Clifford gates to the terms."""
    scatter_occupancy: float
    """Fraction of the thread time in the scatter phase that was busy, in [0, 1]."""
    gather_occupancy: float
    """Fraction of the thread time in the gather phase and separate truncation that was busy."""
    scatter_balance: float | None = None
    """Mean busy time divided by the busy time of the busiest thread of each scatter phase."""
    gather_balance: float | None = None
    """The same ratio for the gather phase and separate truncation."""
    combined_s: float = 0.0
    """Wall seconds of passes that gather one gate and scatter the next gate."""
    combined_occupancy: float | None = None
    """Fraction of the thread time in the combined passes that was busy."""
    combined_balance: float | None = None
    """The same ratio as `scatter_balance` for the combined passes."""
    largest_partition: int | None = None
    """Terms in the largest partition at the end of the run."""
    peak_terms: int | None = None
    """Largest number of live terms after a gate."""
    tasks_taken: int | None = None
    """Partition tasks that a thread took from another thread."""
    scatter_busy_s: list[float] = field(default_factory=list)
    """Busy seconds of each thread in the scatter phase."""
    gather_busy_s: list[float] = field(default_factory=list)
    """Busy seconds of each thread in the gather phase and separate truncation."""
    combined_busy_s: list[float] = field(default_factory=list)
    """Busy seconds of each thread in the combined passes."""


class LogParser:
    """
    Parse a propaq JSONL log file into typed event lists.
    """

    def __init__(self, filename: str) -> None:
        """Build a LogParser for the given log file, reading all events into memory."""
        self._filename = filename
        self._gate_events: list[GateEvent] = []
        self._truncation_events: list[TruncationEvent] = []
        self._surrogate_merge_events: list[SurrogateMergeEvent] = []
        self._engine_phases_events: list[EnginePhasesEvent] = []
        self._load()

    def _load(self) -> None:
        self._gate_events.clear()
        self._truncation_events.clear()
        self._surrogate_merge_events.clear()
        self._engine_phases_events.clear()
        with open(self._filename, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                kind = ev["event"]
                if kind == "gate":
                    self._gate_events.append(
                        GateEvent(
                            gate_idx=ev["gate_idx"],
                            layer_idx=ev["layer_idx"],
                            terms=ev["terms"],
                            ms_per_gate=ev["ms_per_gate"],
                            qiskit_gate_idx=ev.get("qiskit_gate_idx"),
                            monomials=ev.get("monomials"),
                        )
                    )
                elif kind == "truncation":
                    self._truncation_events.append(
                        TruncationEvent(
                            gate_idx=ev["gate_idx"],
                            layer_idx=ev["layer_idx"],
                            trigger=ev["trigger"],
                            terms_before=ev["terms_before"],
                            terms_after=ev["terms_after"],
                            terms_gained=ev["terms_gained"],
                            terms_discarded=ev["terms_discarded"],
                            discarded_coeff_l1=ev["discarded_coeff_l1"],
                            discarded_coeff_max=ev["discarded_coeff_max"],
                            weight_cutoff=ev["weight_cutoff"],
                            coeff_cutoff=ev["coeff_cutoff"],
                            elapsed_ms=ev["elapsed_ms"],
                            qiskit_gate_idx=ev.get("qiskit_gate_idx"),
                        )
                    )
                elif kind == "surrogate_merge":
                    self._surrogate_merge_events.append(
                        SurrogateMergeEvent(
                            gate_idx=ev["gate_idx"],
                            layer_idx=ev["layer_idx"],
                            trigger=ev["trigger"],
                            terms_before=ev["terms_before"],
                            terms_after=ev["terms_after"],
                            terms_discarded=ev["terms_discarded"],
                            monomials_before=ev["monomials_before"],
                            monomials_after=ev["monomials_after"],
                            monomials_discarded=ev["monomials_discarded"],
                            frequency=ev["frequency"],
                            weight=ev["weight"],
                            coefficient=ev["coefficient"],
                            elapsed_ms=ev["elapsed_ms"],
                            qiskit_gate_idx=ev.get("qiskit_gate_idx"),
                        )
                    )
                elif kind == "engine_phases":
                    self._engine_phases_events.append(
                        EnginePhasesEvent(**{k: v for k, v in ev.items() if k != "event"})
                    )

    def reload(self) -> None:
        """Re-read the log file, picking up any new events appended since construction."""
        self._load()

    @property
    def gate_events(self) -> list[GateEvent]:
        """All gate events in file order."""
        return self._gate_events

    @property
    def truncation_events(self) -> list[TruncationEvent]:
        """All truncation events in file order (numerical propagators only)."""
        return self._truncation_events

    @property
    def surrogate_merge_events(self) -> list[SurrogateMergeEvent]:
        """All surrogate merge/truncation events in file order (surrogate propagators only)."""
        return self._surrogate_merge_events

    @property
    def engine_phases_events(self) -> list[EnginePhasesEvent]:
        """The closing engine summary, one per run recorded in this file."""
        return self._engine_phases_events

    @property
    def gate_indices(self) -> list[int]:
        """Indices of gates at which events were logged."""
        return [e.gate_idx for e in self._gate_events]

    @property
    def terms(self) -> list[int]:
        """Live term count sampled at each logged gate."""
        return [e.terms for e in self._gate_events]

    @property
    def monomials(self) -> list[int | None]:
        """Live monomial count sampled at each logged gate.

        This applies only to surrogate propagators. Numerical propagators and old
        log files have None for each entry.
        """
        return [e.monomials for e in self._gate_events]

    @property
    def terms_before(self) -> list[int]:
        """Deduplicated term count before each truncation (numerical propagators only)."""
        return [e.terms_before for e in self._truncation_events]

    @property
    def terms_after(self) -> list[int]:
        """Term count after each truncation (numerical propagators only)."""
        return [e.terms_after for e in self._truncation_events]

    @property
    def terms_gained(self) -> list[int]:
        """New live-term keys created by branching at each gate (numerical propagators only)."""
        return [e.terms_gained for e in self._truncation_events]

    @property
    def terms_discarded(self) -> list[int]:
        """Number of terms dropped at each truncation (numerical propagators only)."""
        return [e.terms_discarded for e in self._truncation_events]

    @property
    def discarded_coeff_l1(self) -> list[float]:
        """Sum of |coeff| discarded at each truncation (spectral weight lost)."""
        return [e.discarded_coeff_l1 for e in self._truncation_events]

    @property
    def discarded_coeff_max(self) -> list[float]:
        """Largest |coeff| discarded at each truncation (worst-case information loss)."""
        return [e.discarded_coeff_max for e in self._truncation_events]

    @property
    def qiskit_gate_indices(self) -> list[int | None]:
        """Qiskit gate index at each logged gate event, or None for non-Qiskit circuits."""
        return [e.qiskit_gate_idx for e in self._gate_events]

    @property
    def ms_per_gate(self) -> list[float]:
        """Wall time (ms) to apply each logged gate."""
        return [e.ms_per_gate for e in self._gate_events]

    @property
    def elapsed_ms(self) -> list[float]:
        """Wall time (ms) for each truncation step (numerical propagators only)."""
        return [e.elapsed_ms for e in self._truncation_events]

    @property
    def monomials_before(self) -> list[int]:
        """Exact total monomial count before each surrogate merge (surrogate propagators only)."""
        return [e.monomials_before for e in self._surrogate_merge_events]

    @property
    def monomials_after(self) -> list[int]:
        """Exact total monomial count after each surrogate merge (surrogate propagators only)."""
        return [e.monomials_after for e in self._surrogate_merge_events]

    @property
    def monomials_discarded(self) -> list[int]:
        """Number of monomials dropped at each surrogate merge (surrogate propagators only)."""
        return [e.monomials_discarded for e in self._surrogate_merge_events]
