"""
Parse the JSONL log files of the `Logger` class.

The engine applies the circuit in the Heisenberg picture, from the last gate to the
first. Gate indices follow this execution order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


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

    Numerical propagators truncate at each gate.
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
    The number of new terms from the branches of this gate.
    """
    terms_discarded: int
    """
    The number of branches that the cutoff rejected at this gate.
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

    `TruncationEvent.terms_discarded` has a different meaning, because it counts rejected
    branches.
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
    """

    partitions: int
    """
    The number of hash partitions, which is also the number of workers.
    """
    scan_s: float
    """
    The wall time of the scan phase in seconds. This phase reads rows and emits branches.
    """
    absorb_s: float
    """
    The wall time of the absorb phase in seconds. This phase merges routed branches.
    """
    claims_s: float
    """
    The wall time of the rescue round of the pair rule in seconds.
    """
    scan_occupancy: float
    """
    The busy fraction of the thread pool in the scan phase, in [0, 1].
    """
    absorb_occupancy: float
    """
    The busy fraction of the thread pool in the absorb phase, in [0, 1].
    """
    claims_occupancy: float
    """
    The busy fraction of the thread pool in the rescue round, in [0, 1].
    """
    terms: int
    """
    The number of live terms at the end of the run.
    """
    inline_positions: int
    """
    The number of key positions that each row stores inline.
    """
    overflow_rows: int
    """
    The number of rows whose keys exceed the inline capacity. Each read needs a lookup.
    """
    overflow_share: float
    """
    The fraction of `terms` in `overflow_rows`.
    """
    visited: int
    """
    The number of rows that the scan read.
    """
    emitted: int
    """
    The number of branches that the scan emitted.
    """
    declined: int
    """
    The number of branches that the cutoff rejected before their creation.
    """
    emitted_share: float
    """
    The ratio of `emitted` to `visited`.
    """
    declined_share: float
    """
    The ratio of `declined` to `visited`.
    """
    exchange_hits: int
    """
    The number of emitted branches whose key already existed at the destination.
    """
    exchange_hit_share: float
    """
    The ratio of `exchange_hits` to `emitted`.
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
        The number of new terms from the branches of each gate for numerical propagators.
        """
        return [e.terms_gained for e in self._truncation_events]

    @property
    def terms_discarded(self) -> list[int]:
        """
        The number of rejected branches at each truncation for numerical propagators.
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
