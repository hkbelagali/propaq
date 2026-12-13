"""Run public Python tests against an isolated production extension build."""

import argparse
import importlib.util
import sys
from pathlib import Path


def load_runtime(path: Path) -> None:
    """Load the selected runtime before importing compiler or test modules."""
    spec = importlib.util.spec_from_file_location("propaq._rust_core", path.resolve())
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load production extension from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["propaq._rust_core"] = module
    spec.loader.exec_module(module)


def main() -> None:
    """Load the selected native module before importing propaq or pytest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args, pytest_args = parser.parse_known_args()
    load_runtime(args.native)
    import pytest

    raise SystemExit(pytest.main(pytest_args))


if __name__ == "__main__":
    main()
