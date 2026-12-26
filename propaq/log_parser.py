"""
Parse the JSONL log files of the `Logger` class.

The engine applies the circuit in the Heisenberg picture, from the last gate to the
first. Gate indices follow this execution order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class GateEvent:
    """
    A logged gate application.
    """

    gate_idx: int
    """
    The index of the gate in engine execution order, starting from 0.
    """
    layer_idx: int
    """
    The index of the layer in engine execution order, starting from 0.
    """
    terms: int
    """
    The number of live terms after this gate.
    """
    ms_per_gate: float
    """
    The wall time of this gate in milliseconds.
    """
    qiskit_gate_idx: int | None
    """
    The index of the originating Qiskit gate, or None for other circuits or old log files.
    """
    monomials: int | None
    """
    The number of live monomials, or None for numerical propagators.
    """


@dataclass
class TruncationEvent:
    """
    A logged truncation of a numerical propagator.

    `SurrogateMergeEvent` is the equivalent event of a surrogate propagator.
    """

    gate_idx: int
    """
    The index of the gate in engine execution order, starting from 0.
    """
    layer_idx: int
    """
    The index of the layer in engine execution order, starting from 0.
    """
    trigger: str
    """
    The trigger of the event, which is always `"emit"`.

    Numerical propagators apply the limits after each gate.
    """
    terms_before: int
    """
    The number of distinct terms before truncation.
    """
    terms_after: int
    """
    The number of terms after truncation.
    """
    terms_gained: int
    """
    The increase of the number of terms by this gate, before the truncation.
    """
    terms_discarded: int
    """
    The number of terms that the truncation removed after this gate.
    """
    discarded_coeff_l1: float
    """
    The sum of the discarded coefficient magnitudes at this gate.
    """
    discarded_coeff_max: float
    """
    The largest discarded coefficient magnitude at this gate.
    """
    weight_cutoff: int | None
    """
    The weight cutoff, or None.
    """
    coeff_cutoff: float
    """
    The coefficient cutoff.
    """
    elapsed_ms: float
    """
    The wall time of the complete gate application in milliseconds.
    """
    qiskit_gate_idx: int | None
    """
    The index of the originating Qiskit gate, or None for other circuits.
    """


@dataclass
class SurrogateMergeEvent:
    """
    A logged truncation of a surrogate propagator.
    """

    gate_idx: int
    """
    The index of the gate in engine execution order, starting from 0.
    """
    layer_idx: int
    """
    The index of the layer in engine execution order, starting from 0.
    """
    trigger: str
    """
    The trigger of the event, which is always `"emit"`.

    The surrogate build truncates after each gate.
    """
    terms_before: int
    """
    The number of distinct terms before truncation.
    """
    terms_after: int
    """
    The number of terms after truncation.
    """
    terms_discarded: int
    """
    The difference between `terms_before` and `terms_after`.
    """
    monomials_before: int
    """
    The total number of monomials in all coefficients before truncation.
    """
    monomials_after: int
    """
    The total number of monomials in all coefficients after truncation.
    """
    monomials_discarded: int
    """
    The number of discarded monomials.
    """
    frequency: int | None
    """
    The `FrequencyTruncator` cutoff, or None.
    """
    weight: int | None
    """
    The `WeightTruncator` cutoff, or None.
    """
    coefficient: float | None
    """
    The `CoefficientTruncator` cutoff, or None.
    """
    elapsed_ms: float
    """
    The wall time of the truncation in milliseconds.

    `GateEvent.ms_per_gate` gives the time of the gate application.
    """
    qiskit_gate_idx: int | None
    """
    The index of the originating Qiskit gate, or None for other circuits.
    """


@dataclass
class EnginePhasesEvent:
    """
    The summary that the propagation engine logs at the end of each run.

    Surrogate builds do not record the fields that have a default value.
    """

    workers: int
    """
    The number of worker threads.
    """
    partitions: int
    """
    The number of partitions of the operator at the end of the run.
    """
    terms: int
    """
    The number of live terms at the end of the run.
    """
    visited: int
    """
    The number of terms that the gates read, summed over all gates.
    """
    scatter_s: float
    """
    The wall time of the scatter phase in seconds. The threads apply a gate and emit new terms.
    """
    gather_s: float
    """
    The wall time of the gather phase in seconds. Each partition merges the terms that it receives.
    """
    truncation_s: float
    """
    The wall time in seconds of truncation that ran apart from the gather phase.
    """
    noise_s: float
    """
    The wall time of noise in seconds.
    """
    resize_s: float
    """
    The wall time in seconds that splits or joins partitions.
    """
    frame_s: float
    """
    The wall time in seconds that applies deferred Clifford gates to the terms.
    """
    scatter_occupancy: float
    """
    The busy fraction of the thread time in the scatter phase, in [0, 1].
    """
    gather_occupancy: float
    """
    The busy fraction of the thread time in the gather phase and separate truncation, in [0, 1].
    """
    scatter_balance: float | None = None
    """
    The mean busy time divided by the busy time of the busiest thread in each scatter phase.
    """
    gather_balance: float | None = None
    """
    The same ratio as `scatter_balance` for the gather phase and separate truncation.
    """
    combined_s: float = 0.0
    """
    The wall time in seconds of passes that gather one gate and scatter the next gate.
    """
    combined_occupancy: float | None = None
    """
    The busy fraction of the thread time in the combined passes, in [0, 1].
    """
    combined_balance: float | None = None
    """
    The same ratio as `scatter_balance` for the combined passes.
    """
    largest_partition: int | None = None
    """
    The number of terms in the largest partition at the end of the run.
    """
    peak_terms: int | None = None
    """
    The largest number of live terms after a gate.
    """
    tasks_taken: int | None = None
    """
    The number of partition tasks that a thread took from another thread.
    """
    scatter_busy_s: list[float] = field(default_factory=list)
    """
    The busy time of each thread in the scatter phase, in seconds.
    """
    gather_busy_s: list[float] = field(default_factory=list)
    """
    The busy time of each thread in the gather phase and separate truncation, in seconds.
    """
    combined_busy_s: list[float] = field(default_factory=list)
    """
    The busy time of each thread in the combined passes, in seconds.
    """


class LogParser:
    """
    A parser that converts a propaq JSONL log file to typed event lists.
    """

    def __init__(self, filename: str) -> None:
        """
        Read all events of a log file into memory.

        Args:
            filename: The path of the log file.
        """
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
        """
        Read the log file again to include new events.
        """
        self._load()

    @property
    def gate_events(self) -> list[GateEvent]:
        """
        All gate events in file order.
        """
        return self._gate_events

    @property
    def truncation_events(self) -> list[TruncationEvent]:
        """
        All truncation events in file order for numerical propagators.
        """
        return self._truncation_events

    @property
    def surrogate_merge_events(self) -> list[SurrogateMergeEvent]:
        """
        All truncation events in file order for surrogate propagators.
        """
        return self._surrogate_merge_events

    @property
    def engine_phases_events(self) -> list[EnginePhasesEvent]:
        """
        The engine summaries, with one for each run in the file.
        """
        return self._engine_phases_events

    @property
    def gate_indices(self) -> list[int]:
        """
        The index of each logged gate.
        """
        return [e.gate_idx for e in self._gate_events]

    @property
    def terms(self) -> list[int]:
        """
        The number of live terms at each logged gate.
        """
        return [e.terms for e in self._gate_events]

    @property
    def monomials(self) -> list[int | None]:
        """
        The number of live monomials at each logged gate.

        Each entry is None for numerical propagators and old log files.
        """
        return [e.monomials for e in self._gate_events]

    @property
    def terms_before(self) -> list[int]:
        """
        The number of distinct terms before each truncation for numerical propagators.
        """
        return [e.terms_before for e in self._truncation_events]

    @property
    def terms_after(self) -> list[int]:
        """
        The number of terms after each truncation for numerical propagators.
        """
        return [e.terms_after for e in self._truncation_events]

    @property
    def terms_gained(self) -> list[int]:
        """
        The increase of the number of terms by each gate for numerical propagators.
        """
        return [e.terms_gained for e in self._truncation_events]

    @property
    def terms_discarded(self) -> list[int]:
        """
        The number of terms that each truncation removed for numerical propagators.
        """
        return [e.terms_discarded for e in self._truncation_events]

    @property
    def discarded_coeff_l1(self) -> list[float]:
        """
        The sum of the discarded coefficient magnitudes at each truncation.
        """
        return [e.discarded_coeff_l1 for e in self._truncation_events]

    @property
    def discarded_coeff_max(self) -> list[float]:
        """
        The largest discarded coefficient magnitude at each truncation.
        """
        return [e.discarded_coeff_max for e in self._truncation_events]

    @property
    def qiskit_gate_indices(self) -> list[int | None]:
        """
        The Qiskit gate index of each logged gate, or None for other circuits.
        """
        return [e.qiskit_gate_idx for e in self._gate_events]

    @property
    def ms_per_gate(self) -> list[float]:
        """
        The wall time of each logged gate in milliseconds.
        """
        return [e.ms_per_gate for e in self._gate_events]

    @property
    def elapsed_ms(self) -> list[float]:
        """
        The wall time of each truncation event in milliseconds for numerical propagators.
        """
        return [e.elapsed_ms for e in self._truncation_events]

    @property
    def monomials_before(self) -> list[int]:
        """
        The total number of monomials before each truncation for surrogate propagators.
        """
        return [e.monomials_before for e in self._surrogate_merge_events]

    @property
    def monomials_after(self) -> list[int]:
        """
        The total number of monomials after each truncation for surrogate propagators.
        """
        return [e.monomials_after for e in self._surrogate_merge_events]

    @property
    def monomials_discarded(self) -> list[int]:
        """
        The number of discarded monomials at each truncation for surrogate propagators.
        """
        return [e.monomials_discarded for e in self._surrogate_merge_events]
