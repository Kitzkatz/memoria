"""A tiny, honest hardware probe: what float32 GEMM rate can numpy reach on this machine?

This is a *proxy* peak (numpy -> BLAS sgemm), good for a utilisation denominator when you do
not know your CPU's theoretical peak. There is deliberately no integer probe: numpy's int8
matmul is not an optimised kernel and would understate GOPS badly -- set PERF_PEAK_GOPS yourself.
"""
from __future__ import annotations

import time
from typing import Dict


def probe_gflops(seconds: float = 1.0, size: int = 768) -> Dict[str, float]:
    import numpy as np

    rng = np.random.default_rng(0)
    a = rng.random((size, size), dtype=np.float32)
    b = rng.random((size, size), dtype=np.float32)
    a @ b                                                    # warm up BLAS threads
    flops_each = 2.0 * size ** 3
    runs = 0
    best = float("inf")
    started = time.perf_counter()
    while time.perf_counter() - started < max(0.05, seconds) or runs < 3:
        t0 = time.perf_counter()
        a @ b
        best = min(best, time.perf_counter() - t0)
        runs += 1
    return {"gflops": flops_each / best / 1e9, "size": size, "runs": runs, "best_s": best, "method": "numpy float32 matmul (BLAS)"}
