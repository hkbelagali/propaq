"""Load this example's local Rust build without changing installed propaq."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _load():
    path = Path(__file__).parent / "native/target/release/lib_adaptive_frames_native.so"
    if not path.is_file():
        raise ImportError(
            "Build the example first with bash examples/papers/adaptive_frames/build_native.sh"
        )
    spec = spec_from_file_location("_adaptive_frames_native", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the example extension from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AdaptiveFrameState = _load().AdaptiveFrameState
