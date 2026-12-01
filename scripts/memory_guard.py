"""Run a command with a memory budget for its process group (Linux)."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "propaq/compiler/guard.py"), run_name="__main__"
    )
