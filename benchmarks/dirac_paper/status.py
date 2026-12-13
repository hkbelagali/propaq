"""Export all committed time points while a full trajectory is running."""

from __future__ import annotations

import argparse
import csv
import errno
import json
import time
from pathlib import Path
from typing import Any


def read_checkpoint(root: Path) -> dict[str, Any] | None:
    """Retry a stale shared-filesystem handle during an atomic manifest replacement."""
    for trial in range(10):
        try:
            path = root / "progress.json"
            if not path.exists():
                path = root / "checkpoint.json"
            result: dict[str, Any] = json.loads(path.read_text())
            return result
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno != errno.ESTALE or trial == 9:
                raise
            time.sleep(0.05)
    raise RuntimeError("checkpoint read did not complete")


def export(roots: list[Path], output: Path) -> str:
    """Write a status snapshot and CSV without loading the large operator states."""
    text = [
        "# Full interacting trajectory checkpoint status",
        "",
        "This is a snapshot of committed checkpoints. Refresh it with the status command.",
        "A saved running status does not prove that its Slurm allocation is still active.",
        "Partial gates do not represent an additional completed physical time point.",
        "",
        "| U/t | Saved status | Completed time | Target time | Partial gates | Current terms | Peak RSS GiB | Last absolute error |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = []
    for root in roots:
        state = read_checkpoint(root)
        if state is None:
            text.append(f"| {root.name} | no checkpoint yet | | | | | | |")
            continue
        config = state["config"]
        last = state["records"][-1]
        current_terms = state["events"][-1]["terms"] if state["events"] else last["terms"]
        peak = max((event["rss_gib"] for event in state["events"]), default=0)
        text.append(
            f"| {config['interaction']:g} | {state['status']} | {last['time']:.3f} | {config['steps'] * config['dt']:.3f} | {state['gate_offset']}/{state['gates_per_step']} | {current_terms} | {peak:.3f} | {last['absolute_error']:.6g} |"
        )
        for point in state["records"]:
            rows.append({"U": config["interaction"], "cutoff": config["cutoff"], **point})
    text.extend(
        [
            "",
            "The calculation uses direct 72-mode Dirac propagation of the total doublon",
            "observable on the full 6 x 6 periodic lattice. There is no Gaussian factorization.",
            "Both spin weights are bounded by two. The coefficient cutoff is 0.001.",
            "The reference is a 396900-state fixed-spin simulation of the identical Trotter gates.",
            "The error column measures coefficient-truncation error against that reference.",
            "It does not include the difference between Trotter and continuous-time dynamics.",
            "",
            "Scalar results are saved in progress.json when operator checkpoint writes are disabled.",
            "Those scalar results do not contain a resumable operator state.",
            "Earlier operator checkpoints remain at their original saved gate boundaries.",
        ]
    )
    rendered = "\n".join(text) + "\n"
    output.write_text(rendered, encoding="utf-8")
    if rows:
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rendered


def main() -> None:
    """Refresh a report from the latest durable trajectory checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.roots, args.output))


if __name__ == "__main__":
    main()
