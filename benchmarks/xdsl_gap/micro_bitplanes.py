"""Compare BMI2 bit compaction with shifts on the allocated benchmark CPU."""

import ctypes
import json
import time

import numpy as np

from propaq import Pauli
from propaq.compiler.codegen.llvm import _Emitter, compile_batch


def run() -> None:
    """Measure the compiled bit-compaction alternatives on identical inputs."""
    count = 200000
    rng = np.random.default_rng(92)
    keys = rng.integers(0, 2**64, size=(count, 2), dtype=np.uint64)
    keys[:, 1] &= 255
    generator = np.array([3 << 14 | 3 << 40, 0], dtype=np.uint64)
    output = np.zeros((count, 2, 2), dtype=np.uint64)
    factors = np.zeros((count, 2, 2), dtype=np.float64)
    counts = np.zeros(count, dtype=np.uint32)
    signature = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    init = _Emitter.__init__
    result = {}
    for variant in ("bmi2", "shifts"):
        if variant == "shifts":

            def without_bmi2(self, *args, **kwargs):
                init(self, *args, **kwargs)
                self.pext = self.pdep = None

            _Emitter.__init__ = without_bmi2
        try:
            kernel = compile_batch(Pauli, 36)
        finally:
            _Emitter.__init__ = init
        function = signature(kernel.address)
        args = (
            keys.ctypes.data,
            count,
            generator.ctypes.data,
            0.37,
            output.ctypes.data,
            factors.ctypes.data,
            counts.ctypes.data,
        )
        for _ in range(5):
            assert function(*args) == 0
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            for _ in range(20):
                assert function(*args) == 0
            samples.append((time.perf_counter() - start) / 20)
        result[variant] = {"seconds": samples, "min_ns_per_row": min(samples) / count * 1e9}
    print("BITPLANES " + json.dumps(result), flush=True)
