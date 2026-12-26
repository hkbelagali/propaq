"""
Run the example scripts and notebooks one at a time under the memory guard.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook(path: Path, output: Path) -> None:
    """
    Run the cells of a notebook in one IPython process and save their outputs.

    Args:
        path: The path of the notebook.
        output: The path of the executed notebook. Relative file writes from cells
            go to a sibling directory with the notebook stem as its name.
    """
    import nbformat
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from IPython.utils.capture import capture_output

    document = nbformat.read(path, as_version=4)
    for cell in document.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    shell = TerminalInteractiveShell.instance(simple_prompt=True)
    if any("matplotlib" in cell.source for cell in document.cells if cell.cell_type == "code"):
        shell.run_line_magic("matplotlib", "inline")
    shell.display_formatter.active_types = list(shell.display_formatter.formatters)
    working_dir = output.with_suffix("")
    working_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(working_dir)
    sys.path.insert(0, str(path.parent))
    count = 0
    for index, cell in enumerate(document.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        start = time.monotonic()
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        cell.execution_count = count
        cell.outputs = []
        for name, text in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if text:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
        for display in captured.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=display.data, metadata=display.metadata)
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(document, output)
        print(f"cell {index}: {time.monotonic() - start:.2f}s", flush=True)
        if result.error_before_exec or result.error_in_exec:
            print(captured.stdout, captured.stderr, file=sys.stderr)
            result.raise_error()


def main() -> int:
    """
    Run the selected examples, save their results in `target`, and return the exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "target/examples")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.worker:
        path = args.paths[0].resolve()
        notebook(path, output / path.relative_to(ROOT))
        return 0
    paths = args.paths or sorted(
        [*ROOT.joinpath("examples").rglob("*.ipynb"), *ROOT.joinpath("examples").rglob("*.py")]
    )
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = dict(os.environ)
    for name, value in {
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "32",
        "CARGO_PROFILE_RELEASE_LTO": "false",
        "CARGO_PROFILE_RELEASE_DEBUG": "0",
    }.items():
        env.setdefault(name, value)
    for directory in ["matplotlib", "ipython", "julia-depot"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    env.update(
        PYTHONPATH=str(ROOT),
        MPLBACKEND="Agg",
        CARGO_BUILD_JOBS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",
        JAX_PLATFORMS="cpu",
        JULIA_NUM_THREADS="1",
        JULIA_IMAGE_THREADS="1",
        JULIA_CPU_THREADS="1",
        JULIA_NUM_GC_THREADS="1",
        JULIA_HEAP_SIZE_HINT="192M",
        JULIA_NUM_PRECOMPILE_TASKS="1",
        JULIA_PKG_PRECOMPILE_AUTO="0",
        JULIA_DEPOT_PATH=str(output / "julia-depot")
        + os.pathsep
        + env.get("JULIA_DEPOT_PATH", str(Path.home() / ".julia")),
        MPLCONFIGDIR=str(output / "matplotlib"),
        IPYTHONDIR=str(output / "ipython"),
    )
    for path in paths:
        path = path.resolve()
        relative = path.relative_to(ROOT)
        env["PROPAQ_EXAMPLE_BUILD_DIR"] = str(output / "build" / path.stem)
        command = [sys.executable, str(path)]
        if path.suffix == ".ipynb":
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--output-dir",
                str(output),
                str(path),
            ]
        log = output / relative.with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        working_dir = output / relative.with_suffix("")
        working_dir.mkdir(parents=True, exist_ok=True)
        print(f"START {relative}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/memory_guard.py"), "--", *command],
                cwd=working_dir,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            print(log.read_text()[-12000:], file=sys.stderr)
            return result.returncode
        print(f"PASS {relative}: {log.read_text().splitlines()[-1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
