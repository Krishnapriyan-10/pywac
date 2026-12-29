"""Reproducible benchmark suite comparing CPython vs pywac (speed, RAM, cache)."""

import argparse
import array
import copy
import gc
import math
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable

import pywac


# =====================================================================
# Self-Contained Benchmark Workloads (module-level for helper discovery)
# =====================================================================

def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)


def estimate_pi(n: int) -> float:
    total: float = 0.0
    dx: float = 1.0 / float(n)
    for i in range(n):
        x: float = (float(i) + 0.5) * dx
        total += (1.0 - x * x) ** 0.5
    return 4.0 * total * dx


def is_prime(num: int) -> bool:
    if num < 2:
        return False
    if num == 2:
        return True
    if num % 2 == 0:
        return False
    limit: int = int(num ** 0.5)
    d: int = 3
    while d <= limit:
        if num % d == 0:
            return False
        d += 2
    return True


def count_primes(limit: int) -> int:
    if limit < 2:
        return 0
    count: int = 1
    candidate: int = 3
    while candidate <= limit:
        if is_prime(candidate):
            count += 1
        candidate += 2
    return count


def sum_array_alloc(n: int) -> int:
    arr: list[int] = [0] * n
    for i in range(n):
        arr[i] = i
    total: int = 0
    for i in range(n):
        total += arr[i]
    return total


def _step_pos(pos: float, vel: float, dt: float) -> float:
    return pos + vel * dt


def _bounce_pos(pos: float, box: float) -> float:
    if pos < 0.0:
        return -pos
    if pos > box:
        return box - (pos - box)
    return pos


def _bounce_vel(pos: float, vel: float, box: float) -> float:
    if pos < 0.0 or pos > box:
        return -vel
    return vel


def _clamp_box(val: float, box: float) -> float:
    return min(max(val, 0.0), box)


def step_particles(state: list[float], steps: int, dt: float, box: float) -> list[float]:
    n: int = len(state) // 4
    for _ in range(steps):
        for i in range(n):
            base: int = i * 4
            nx: float = _step_pos(state[base], state[base + 2], dt)
            ny: float = _step_pos(state[base + 1], state[base + 3], dt)
            state[base + 2] = _bounce_vel(nx, state[base + 2], box)
            state[base + 3] = _bounce_vel(ny, state[base + 3], box)
            state[base] = _clamp_box(_bounce_pos(nx, box), box)
            state[base + 1] = _clamp_box(_bounce_pos(ny, box), box)
    return state


def moving_average(samples: list[float], window: int) -> list[float]:
    n: int = len(samples)
    if n == 0 or window <= 0:
        return [0.0] * 0
    out: list[float] = [0.0] * n
    running: float = 0.0
    for i in range(n):
        running += samples[i]
        if i >= window:
            running -= samples[i - window]
        count: int = min(i + 1, window)
        out[i] = running / float(count)
    return out


def tiny_add(a: int, b: int) -> int:
    return a + b


# =====================================================================
# Measurement Helpers
# =====================================================================

def _clone_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for item in args:
        if isinstance(item, array.array):
            out.append(array.array(item.typecode, item))
        else:
            out.append(copy.deepcopy(item))
    return tuple(out)


def _outputs_match(expected: Any, actual: Any) -> bool:
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, float):
        return math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            _outputs_match(a, b) for a, b in zip(expected, actual)
        )
    return expected == actual


def _fmt_time(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{seconds:.4f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3f} ms"
    return f"{seconds * 1e6:.2f} us"


def _fmt_ram(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.2f} KB"


def _measure(
    fn: Callable, args: tuple[Any, ...], *, is_pywac: bool, repeats: int
) -> tuple[Any, float, int]:
    gc.collect()
    tracemalloc.start()
    result = fn(*_clone_args(args))
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram = py_peak + (getattr(fn, "last_memory_bytes", 0) if is_pywac else 0)

    call_sets = [_clone_args(args) for _ in range(repeats)]
    t0 = time.perf_counter()
    for call_args in call_sets:
        fn(*call_args)
    avg_time = (time.perf_counter() - t0) / repeats
    return result, avg_time, peak_ram


def _make_particles(n: int, box: float) -> list[float]:
    state: list[float] = []
    for i in range(n):
        x = ((i * 37 + 13) % 97) / 97.0 * box
        y = ((i * 61 + 29) % 97) / 97.0 * box
        vx = (((i * 29) % 19) - 9) * 0.35 + 0.2
        vy = (((i * 43) % 19) - 9) * 0.35 - 0.2
        state.extend((x, y, vx, vy))
    return state


def run_benchmarks(*, quick: bool = False, repeats: int = 3) -> int:
    if quick:
        fib_n = 24
        pi_n = 50_000
        prime_n = 5_000
        arr_n = 25_000
        part_n, part_steps = 50, 20
        sig_n = 5_000
        micro_repeats = 200
    else:
        fib_n = 31
        pi_n = 500_000
        prime_n = 50_000
        arr_n = 500_000
        part_n, part_steps = 200, 200
        sig_n = 100_000
        micro_repeats = 5_000

    particles = _make_particles(part_n, 10.0)
    signal_list = [math.sin(i * 0.01) for i in range(sig_n)]
    signal_buf = array.array("d", signal_list)

    cases: list[tuple[str, Callable, tuple[Any, ...], tuple[Any, ...], int]] = [
        (f"Recursion: fib({fib_n})", fib, (fib_n,), (fib_n,), repeats),
        (f"Calculus: estimate_pi({pi_n:,})", estimate_pi, (pi_n,), (pi_n,), repeats),
        (f"Primes: count_primes({prime_n:,})", count_primes, (prime_n,), (prime_n,), repeats),
        (f"Arena: sum_array_alloc({arr_n:,})", sum_array_alloc, (arr_n,), (arr_n,), repeats),
        (
            f"Physics: {part_n} pts x {part_steps} steps",
            step_particles,
            (particles, part_steps, 0.05, 10.0),
            (particles, part_steps, 0.05, 10.0),
            repeats,
        ),
        (
            f"Signals (list): moving_avg({sig_n:,})",
            moving_average,
            (signal_list, 32),
            (signal_list, 32),
            repeats,
        ),
        (
            f"Signals (array('d')): moving_avg({sig_n:,})",
            moving_average,
            (signal_list, 32),
            (signal_buf, 32),
            repeats,
        ),
        ("Micro-call: tiny_add(10, 20)", tiny_add, (10, 20), (10, 20), micro_repeats),
    ]

    print(f"Python {sys.version.split()[0]} | mode={'quick' if quick else 'full'} | repeats={repeats}")
    print()
    print("| Workload | CPython | pywac | Speedup | Peak RAM (CPython / pywac) |")
    print("| :--- | :---: | :---: | :---: | :---: |")

    compiled_cache: dict[str, Callable] = {}
    for label, fn, py_args, wac_args, rep in cases:
        if fn.__name__ not in compiled_cache:
            compiled_cache[fn.__name__] = pywac.compile(fn)
        wac_fn = compiled_cache[fn.__name__]

        py_res, py_t, py_ram = _measure(fn, py_args, is_pywac=False, repeats=rep)
        wac_res, wac_t, wac_ram = _measure(wac_fn, wac_args, is_pywac=True, repeats=rep)

        if not _outputs_match(py_res, wac_res):
            raise AssertionError(f"Output mismatch in '{label}'")

        ratio = py_t / wac_t if wac_t > 0 else float("inf")
        verdict = f"**{ratio:.1f}x faster**" if ratio >= 1.0 else f"{1.0 / ratio:.1f}x slower"
        ram_col = f"{_fmt_ram(py_ram)} / {_fmt_ram(wac_ram)}"
        print(f"| {label} | {_fmt_time(py_t)} | {_fmt_time(wac_t)} | {verdict} | {ram_col} |")

    # Cold compile vs disk cache hit timing
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp)
        t0 = time.perf_counter()
        fn_cold = pywac.compile(step_particles, cache=True, cache_dir=cdir)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        fn_warm = pywac.compile(step_particles, cache=True, cache_dir=cdir)
        warm_ms = (time.perf_counter() - t0) * 1000.0

        assert fn_cold.cache_hit is False and fn_warm.cache_hit is True
        print()
        print(
            f"Disk cache (step_particles, {len(fn_warm.wasm_bytes)}B .wasm): "
            f"cold compile {cold_ms:.2f} ms -> cache hit {warm_ms:.2f} ms"
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPython vs pywac.")
    parser.add_argument("--quick", action="store_true", help="Run smaller sizes for fast CI checks.")
    parser.add_argument("-r", "--repeats", type=int, default=3, help="Timed repeats per workload.")
    args = parser.parse_args()
    return run_benchmarks(quick=args.quick, repeats=max(1, args.repeats))


if __name__ == "__main__":
    raise SystemExit(main())