# pywac — Pure-Python to WebAssembly Compiler

`pywac` is a pure-Python, 3-stage static compiler that compiles typed Python functions directly into standalone, OS-agnostic WebAssembly (`.wasm`) binaries—with zero C compiler (`gcc`/`MSVC`) or LLVM toolchain dependencies.

Designed around the same hybrid model used by Numba and Cython: normal Python handles your application shell (I/O, APIs, UI, libraries), while `@pywac.compile` accelerates numeric hot paths with flat linear memory and compile-time AST optimizations.

- **PyPI:** `https://pypi.org/project/pywac/`
- **Live demo:** `https://Krishnapriyan-10.github.io/pywac/`

---

## Architecture

1. **Frontend (`parser.py`, `typechecker.py`):** Parses Python `ast`, automatically discovers called helper functions, validates static types, and reports line-numbered diagnostics.
2. **Middle-End (`optimizer.py`):** Runs type-aware constant folding, integer-safe algebraic simplification, dead-branch elimination, and unreachable-code removal.
3. **Backend (`opcodes.py`, `encoding.py`, `emitter.py`, `runtime.py`):** Emits standalone `.wasm` bytes directly using LEB128 encoding, manages a contiguous linear RAM arena (8 bytes per element), caches compiled artifacts by SHA-256 hash (`cache.py`), and maps runtime traps back to native Python exceptions inside `wasmtime`.

---

## Key Features

- **Pure-Python Binary Emitter:** Generates valid `.wasm` bytecode directly from Python `ast` without Cython, Rust toolchains, or LLVM.
- **Linear RAM Arena:** Stores `list[int]` and `list[float]` in contiguous 8-byte slots with dynamic `memory.grow`, bounds checks, and O(1) per-call arena resets—avoiding CPython's heap-object overhead.
- **Multi-Function Modules:** Automatically discovers and compiles called helper functions (including chained calls and mutual recursion) into one shared `.wasm` module.
- **Exact Python Semantics:** Matches Python's floor division (`//`) and modulo (`%`) for negative numbers, signed `-0.0` / `NaN` / `inf` handling, negative list indexing (`arr[-1]`), and implicit truthiness.
- **Native Python Exceptions:** Runtime traps translate back into `ZeroDivisionError`, `IndexError`, `ValueError`, `OverflowError`, `MemoryError`, and `RecursionError`.
- **Fast Buffer Protocol:** Accepts `array.array`, `memoryview`, and 1D NumPy `int64`/`float64` arrays via direct byte-block copy.
- **Persistent Disk Cache & Diagnostics:** `@pywac.compile(cache=True)` caches `.wasm` modules by SHA-256 source hash; `pywac.explain(fn)` prints binary size, optimizer savings, and memory model.

---

## Installation

Requires **Python 3.10+** and `wasmtime`.

```bash
pip install pywac
```

For local development from source:

```bash
git clone https://github.com/Krishnapriyan-10/pywac.git
cd pywac
pip install -e . --no-build-isolation --no-deps
```

To run the test suite with `pytest` and the domain showcase:

```bash
pip install -e ".[dev]" --no-build-isolation --no-deps
pytest -v
python examples/showcase.py
```

---

## Quickstart

```python
import pywac


def square_diff(a: float, b: float) -> float:
    d: float = a - b
    return d * d


@pywac.compile(cache=True)
def distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return (square_diff(x1, x2) + square_diff(y1, y2)) ** 0.5


print(distance(0.0, 0.0, 3.0, 4.0))  # 5.0
print(pywac.explain(distance))
```

---

## CLI Usage

```bash
# Compile a function (and its helpers) to a standalone .wasm file
pywac build script.py my_func -o my_func.wasm

# Inspect binary size, optimization passes, helpers, and memory model
pywac inspect script.py my_func

# Benchmark CPython vs pywac (speed + peak RAM + exact output check)
pywac bench script.py fib --args 32 --repeats 3

# Clear cached .wasm files on disk
pywac clear-cache
```

---

## Benchmarks (CPython 3.13 vs `pywac`)

Measured on Windows (x64, Python 3.13.1). Peak RAM includes Python heap (`tracemalloc`) plus WebAssembly linear memory pages. Timings fluctuate across runs depending on CPU throttling, power mode, and background load.

| Workload | CPython 3.13 | `pywac` | Ratio | Peak RAM (CPython / `pywac`) |
| :--- | :---: | :---: | :---: | :---: |
| Recursion: `fib(31)` | `185.687 ms` | `7.450 ms` | **24.9x faster** | `0.48 KB` / `7.59 KB` |
| Calculus: `estimate_pi(500,000)` | `57.450 ms` | `1.130 ms` | **50.8x faster** | `0.38 KB` / `7.12 KB` |
| Primes: `count_primes(50,000)` | `30.118 ms` | `2.628 ms` | **11.5x faster** | `0.28 KB` / `7.05 KB` |
| Arena: `sum_array_alloc(500,000)` | `39.344 ms` | `1.696 ms` | **23.2x faster** | `19.07 MB` / `3.89 MB` |
| Physics: `step_particles` (200 pts x 200 steps) | `22.516 ms` | `826.67 us` | **27.2x faster** | `24.66 KB` / `135.56 KB` |
| Signals: `moving_avg` (`array('d')`, 100,000) | `26.455 ms` | `3.650 ms` | **7.2x faster** | `3.82 MB` / `7.73 MB` |
| Micro-call: `tiny_add(10, 20)` | `0.04 us` | `49.97 us` | `1193.7x slower` | `0.23 KB` / `10.28 KB` |

### Honest Trade-Offs (Where CPython Wins)

- **Micro-calls:** Crossing the Python-to-WebAssembly call boundary has a fixed overhead (`tiny_add`), so one-line calls stay faster in CPython.
- **Copying large external lists & arena RAM:** Packing big Python lists into linear memory adds copy cost, and page-rounded WASM memory can exceed tiny Python allocations on short runs.
- **Engine baseline:** Loading `wasmtime` adds a one-time process footprint; `pywac` pays off on compute-heavy loops and large numeric buffers.

---

## Supported Python Subset

- **Types:** `int` (signed `i64`), `float` (`f64`), `bool` (`i32`), `list[int]`, `list[float]` (plus `array.array` / `memoryview` 1D buffers)
- **Operators:** `+`, `-`, `*`, `/` (true division), `//`, `%`, `**` (`int ** int`, `float ** int`, `x ** 0.5`), unary `+`/`-`/`not`, `and`/`or`, comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), augmented assignments (`+=`, `-=`, `*=`, `/=`, `//=`, `%=`, `**=`)
- **Control Flow:** `if` / `elif` / `else`, ternary `a if cond else b`, `while`, `for i in range(...)` (1–3 args), `break`, `continue`, `pass`, single & mutual recursion, helper function calls
- **Built-ins:** `len()`, `int()`, `float()`, `bool()`, `abs()`, `min()`, `max()`
- **Unsupported / Limits:** Empty list literals (`[]`), chained comparisons (`a < b < c`), direct list comparisons, arbitrary float exponents, ordering comparisons on `bool`, strings, dicts, classes, or integers outside 64-bit signed bounds.

---

## License

MIT License

Copyright (c) 2026 Krishnapriyan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.