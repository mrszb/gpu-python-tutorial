"""Estimate pi by Monte Carlo sampling: Numba on one CPU core, all CPU cores, and the GPU.

Run from the repository root, using the CUDA extra that matches your GPU:

    uv run --extra cu12 python extras/monte_carlo_pi.py
    uv run --extra cu12 python extras/monte_carlo_pi.py -n 1_000_000_000 --skip serial
"""

from __future__ import annotations

import argparse
import math
import random
import time

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------
# CPU, one core
# ---------------------------------------------------------------------------
@njit
def monte_carlo_pi_serial(nsamples: int) -> float:
    acc = 0
    for _ in range(nsamples):
        x = random.random()
        y = random.random()
        if x * x + y * y < 1.0:
            acc += 1
    return 4.0 * acc / nsamples


# ---------------------------------------------------------------------------
# CPU, all cores (prange turns `acc += 1` into a parallel reduction)
# ---------------------------------------------------------------------------
@njit(parallel=True)
def monte_carlo_pi_parallel(nsamples: int) -> float:
    acc = 0
    for _ in prange(nsamples):
        x = random.random()
        y = random.random()
        if x * x + y * y < 1.0:
            acc += 1
    return 4.0 * acc / nsamples


# ---------------------------------------------------------------------------
# GPU: every thread runs its own loop with its own random stream
# ---------------------------------------------------------------------------
def make_gpu_estimator(threads: int = 256, blocks: int = 1024, seed: int = 42):
    """Return a GPU estimator, or None if no usable CUDA GPU is present."""
    try:
        from numba import cuda
        from numba.cuda.random import (
            create_xoroshiro128p_states,
            xoroshiro128p_uniform_float32,
        )
    except ImportError:
        return None
    if not cuda.is_available():
        return None

    @cuda.jit
    def kernel(rng_states, iters, out):
        tid = cuda.grid(1)
        if tid >= out.size:
            return
        acc = 0
        for _ in range(iters):
            # float32: consumer GPUs run float64 at a small fraction of float32 speed
            x = xoroshiro128p_uniform_float32(rng_states, tid)
            y = xoroshiro128p_uniform_float32(rng_states, tid)
            if x * x + y * y < 1.0:
                acc += 1
        out[tid] = acc

    nthreads = threads * blocks
    rng_states = create_xoroshiro128p_states(nthreads, seed=seed)  # built once, reused
    out = cuda.device_array(nthreads, dtype=np.int32)

    def monte_carlo_pi_gpu(nsamples: int) -> float:
        iters = max(1, nsamples // nthreads)
        kernel[blocks, threads](rng_states, iters, out)
        hits = out.copy_to_host().sum(dtype=np.int64)  # copy also waits for the kernel
        return 4.0 * hits / (iters * nthreads)

    return monte_carlo_pi_gpu


def gpu_name() -> str:
    from numba import cuda

    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    major, minor = dev.compute_capability
    return f"{name} (compute capability {major}.{minor})"


def bench(label: str, fn, nsamples: int) -> float:
    fn(min(nsamples, 1_000_000))  # warm-up: JIT compile outside the timing
    t0 = time.perf_counter()
    estimate = fn(nsamples)
    elapsed = time.perf_counter() - t0
    rate = nsamples / elapsed / 1e6
    print(
        f"{label:<14} pi ~ {estimate:.6f}  error {abs(estimate - math.pi):.2e}  "
        f"{elapsed:8.3f} s  {rate:9.1f} M samples/s"
    )
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", "--samples", type=lambda s: int(s.replace("_", "")),
                        default=200_000_000, help="number of samples (default 200_000_000)")
    parser.add_argument("--skip", nargs="*", default=[], choices=["serial", "parallel", "gpu"],
                        help="variants to skip")
    parser.add_argument("--threads", type=int, default=256, help="GPU threads per block")
    parser.add_argument("--blocks", type=int, default=1024, help="GPU blocks")
    args = parser.parse_args()

    print(f"samples: {args.samples:,}")
    times = {}
    if "serial" not in args.skip:
        times["serial"] = bench("CPU 1 core", monte_carlo_pi_serial, args.samples)
    if "parallel" not in args.skip:
        times["parallel"] = bench("CPU all cores", monte_carlo_pi_parallel, args.samples)
    if "gpu" not in args.skip:
        gpu_fn = make_gpu_estimator(args.threads, args.blocks)
        if gpu_fn is None:
            print("GPU            skipped: no usable CUDA GPU (did you pass --extra cu12/cu13?)")
        else:
            print(f"GPU device:    {gpu_name()}")
            times["gpu"] = bench("GPU", gpu_fn, args.samples)

    if "gpu" in times:
        for name in ("serial", "parallel"):
            if name in times:
                print(f"GPU speed-up vs {name}: {times[name] / times['gpu']:.1f}x")


if __name__ == "__main__":
    main()
