"""Comprehensive end-to-end test suite for pywac (works with pytest or plain python)."""

import array
import inspect
import math
from pathlib import Path
import sys
import tempfile
import traceback

import pywac
from pywac.backend.opcodes import WASM_HEADER
from pywac.cli import main as cli_main


# =====================================================================
# Helper Functions Used by Multi-Function Tests (Module-Level Scope)
# =====================================================================

def _helper_square(x: int) -> int:
    return x * x


def _helper_cube(x: int) -> int:
    return x * _helper_square(x)


def _mut_is_even(n: int) -> bool:
    if n == 0:
        return True
    return _mut_is_odd(n - 1)


def _mut_is_odd(n: int) -> bool:
    if n == 0:
        return False
    return _mut_is_even(n - 1)


def _helper_sum_array(arr: list[int]) -> int:
    total: int = 0
    for i in range(len(arr)):
        total += arr[i]
    return total


@pywac.compile
def _already_compiled_scale(x: float, factor: float) -> float:
    return x * factor


def _expect_raises(exc_type: type[BaseException], fn, *args) -> BaseException:
    try:
        res = fn(*args)
    except exc_type as exc:
        return exc
    except Exception as exc:
        raise AssertionError(
            f"Expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"Expected {exc_type.__name__}, but call returned {res!r}")


# =====================================================================
# 1. Strict Runtime Boundary Validation
# =====================================================================

def test_runtime_boundary_validation():
    @pywac.compile
    def sample(a: int, b: float, c: bool, arr: list[int]) -> int:
        return a + int(b) + int(c) + len(arr)

    assert sample(10, 2.5, True, [1, 2, 3]) == 16
    # int is accepted for float parameter
    assert sample(10, 2, False, [1]) == 13

    # Wrong argument count
    _expect_raises(TypeError, sample, 1, 2.0, True)

    # Strict scalar type checks (bool is NOT accepted as int/float; int is NOT bool)
    _expect_raises(TypeError, sample, True, 2.0, True, [1])
    _expect_raises(TypeError, sample, "10", 2.0, True, [1])
    _expect_raises(TypeError, sample, None, 2.0, True, [1])
    _expect_raises(TypeError, sample, 10, True, True, [1])
    _expect_raises(TypeError, sample, 10, "2.5", True, [1])
    _expect_raises(TypeError, sample, 10, 2.5, 1, [1])
    _expect_raises(TypeError, sample, 10, 2.5, True, "not-a-list")
    _expect_raises(TypeError, sample, 10, 2.5, True, [1, "bad"])

    # 64-bit signed integer overflow checks
    _expect_raises(OverflowError, sample, 1 << 63, 2.0, True, [1])
    _expect_raises(OverflowError, sample, -(1 << 63) - 1, 2.0, True, [1])
    _expect_raises(OverflowError, sample, 1, 2.0, True, [1 << 63])

    # Exact 64-bit boundary values must succeed
    @pywac.compile
    def id_int(x: int) -> int:
        return x

    assert id_int((1 << 63) - 1) == (1 << 63) - 1
    assert id_int(-(1 << 63)) == -(1 << 63)


# =====================================================================
# 2. Fast Buffer Inputs (array.array, memoryview, 1D vs 2D checks)
# =====================================================================

def test_fast_buffer_inputs():
    @pywac.compile
    def sum_ints(arr: list[int]) -> int:
        total: int = 0
        for i in range(len(arr)):
            total += arr[i]
        return total

    @pywac.compile
    def dot_floats(a: list[float], b: list[float]) -> float:
        total: float = 0.0
        for i in range(len(a)):
            total += a[i] * b[i]
        return total

    # Fast zero-unpack path (int64 / float64)
    arr_q = array.array("q", [10, -20, 30, 40])
    assert sum_ints(arr_q) == 60
    assert sum_ints(memoryview(arr_q)) == 60

    # Smaller integer buffer format (int32 -> converted cleanly)
    arr_i = array.array("i", [1, 2, 3, 4, 5])
    assert sum_ints(arr_i) == 15

    # Float64 buffer & memoryview
    fa = array.array("d", [1.5, 2.0, -3.0])
    fb = array.array("d", [2.0, 4.0, 1.0])
    assert abs(dot_floats(fa, fb) - 8.0) < 1e-12
    assert abs(dot_floats(memoryview(fa), memoryview(fb)) - 8.0) < 1e-12

    # Float buffer rejected for list[int], 2D buffer rejected, bytes rejected
    _expect_raises(TypeError, sum_ints, fa)
    mv_2d = memoryview(bytearray(4)).cast("B", shape=(2, 2))
    try:
        _expect_raises(TypeError, sum_ints, mv_2d)
    finally:
        mv_2d.release()
    _expect_raises(TypeError, sum_ints, b"abcd")


# =====================================================================
# 3. Line-Number Compile Diagnostics
# =====================================================================

def test_line_number_diagnostics():
    def bad_fn(x: int) -> int:
        y: int = "wrong"  # type: ignore[assignment]
        return x + y

    exc = _expect_raises(pywac.PywacTypeError, pywac.compile, bad_fn)
    msg = str(exc)
    assert exc.lineno is not None and exc.lineno > 0
    assert exc.filename is not None and Path(exc.filename).name == Path(__file__).name
    assert f"line {exc.lineno}" in msg
    assert "^" in msg
    assert "bad_fn" in msg


# =====================================================================
# 4. Optimization Report (pywac.explain)
# =====================================================================

def test_explain_report():
    def sample_opt(x: int) -> int:
        c: int = (10 + 20) * 3
        y: int = (x * 1) + 0
        if False:
            return 999
        return y + c

    compiled = pywac.compile(sample_opt, optimize=True)
    report = pywac.explain(compiled)

    assert "=== pywac report: sample_opt ===" in report
    assert "Signature    : sample_opt(x: int) -> int" in report
    assert "smaller)" in report
    assert "Register-only" in report
    assert "Optimizer    : Enabled" in report

    # Also works directly on an undecorated Python function
    direct_report = pywac.explain(sample_opt)
    assert "sample_opt" in direct_report


# =====================================================================
# 5. Persistent Disk Cache (@pywac.compile(cache=True))
# =====================================================================

def test_disk_caching():
    def cached_calc(n: int) -> int:
        total: int = 0
        for i in range(n):
            total += _helper_square(i)
        return total

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        fn1 = pywac.compile(cached_calc, cache=True, cache_dir=tmp_path)
        assert fn1.cache_enabled is True
        assert fn1.cache_hit is False
        assert fn1(10) == 285

        fn2 = pywac.compile(cached_calc, cache=True, cache_dir=tmp_path)
        assert fn2.cache_hit is True
        assert fn2(10) == 285
        assert "Hit (loaded from disk)" in pywac.explain(fn2)

        # Corrupt cached .wasm file -> pywac must safely ignore and recompile
        for wasm_file in tmp_path.glob("*.wasm"):
            wasm_file.write_bytes(b"corrupted-data")

        fn3 = pywac.compile(cached_calc, cache=True, cache_dir=tmp_path)
        assert fn3.cache_hit is False
        assert fn3(10) == 285

        removed = pywac.clear_cache(cache_dir=tmp_path)
        assert removed >= 2
        assert list(tmp_path.glob("*.wasm")) == []


# =====================================================================
# 6. Native Python Exceptions from Runtime Traps
# =====================================================================

def test_real_python_exceptions():
    @pywac.compile
    def int_div(a: int, b: int) -> int:
        return a // b

    @pywac.compile
    def int_mod(a: int, b: int) -> int:
        return a % b

    @pywac.compile
    def float_div(a: float, b: float) -> float:
        return a / b

    @pywac.compile
    def idx_read(arr: list[int], i: int) -> int:
        return arr[i]

    @pywac.compile
    def bad_range(step: int) -> int:
        total: int = 0
        for i in range(0, 10, step):
            total += i
        return total

    @pywac.compile
    def empty_min(n: int) -> int:
        arr: list[int] = [0] * n
        return min(arr)

    @pywac.compile
    def int_pow_fn(a: int, b: int) -> int:
        return a ** b

    @pywac.compile
    def float_pow_fn(a: float, b: int) -> float:
        return a ** b

    @pywac.compile
    def sqrt_fn(x: float) -> float:
        return x ** 0.5

    @pywac.compile
    def missing_return(x: int) -> int:
        if x > 0:
            return x

    @pywac.compile
    def cast_nan(x: float) -> int:
        return int(x)

    @pywac.compile
    def infinite_rec(n: int) -> int:
        return infinite_rec(n + 1)

    _expect_raises(ZeroDivisionError, int_div, 10, 0)
    _expect_raises(ZeroDivisionError, int_mod, 10, 0)
    _expect_raises(ZeroDivisionError, float_div, 1.0, 0.0)
    _expect_raises(ZeroDivisionError, float_div, 1.0, -0.0)
    _expect_raises(ZeroDivisionError, float_div, 0.0, 0.0)
    _expect_raises(IndexError, idx_read, [1, 2, 3], 3)
    _expect_raises(IndexError, idx_read, [1, 2, 3], -4)
    _expect_raises(ValueError, bad_range, 0)
    _expect_raises(ValueError, empty_min, 0)
    _expect_raises(ValueError, int_pow_fn, 2, -1)
    _expect_raises(ZeroDivisionError, float_pow_fn, 0.0, -2)
    _expect_raises(ZeroDivisionError, float_pow_fn, -0.0, -1)
    _expect_raises(ValueError, sqrt_fn, -4.0)
    _expect_raises(RuntimeError, missing_return, -1)
    _expect_raises(ValueError, cast_nan, float("nan"))
    _expect_raises(RecursionError, infinite_rec, 0)


# =====================================================================
# 7. Multi-Function Calls & Built-ins (abs, min, max, **)
# =====================================================================

def test_multi_function_calls():
    # Chained helpers: entry -> _helper_cube -> _helper_square
    @pywac.compile
    def sum_cubes(n: int) -> int:
        total: int = 0
        for i in range(1, n + 1):
            total += _helper_cube(i)
        return total

    assert sum_cubes(5) == 1 + 8 + 27 + 64 + 125
    report = pywac.explain(sum_cubes)
    assert "_helper_cube" in report and "_helper_square" in report

    # Mutual recursion: _mut_is_even <-> _mut_is_odd
    compiled_even = pywac.compile(_mut_is_even)
    assert compiled_even(0) is True
    assert compiled_even(17) is False
    assert compiled_even(42) is True

    # Shared linear memory between entry function and helper
    @pywac.compile
    def build_and_sum(n: int) -> int:
        arr: list[int] = [0] * n
        for i in range(n):
            arr[i] = i + 1
        return _helper_sum_array(arr)

    assert build_and_sum(100) == 5050

    # Calling a helper that was itself decorated with @pywac.compile
    @pywac.compile
    def scaled_sum(a: float, b: float) -> float:
        return _already_compiled_scale(a, 2.5) + _already_compiled_scale(b, 2.5)

    assert abs(scaled_sum(4.0, 6.0) - 25.0) < 1e-12

    # Explicit helpers=[...] override for nested/local functions
    def local_double(x: int) -> int:
        return x * 2

    @pywac.compile(helpers=[local_double])
    def use_local(x: int) -> int:
        return local_double(x) + 1

    assert use_local(20) == 41


def test_builtins_abs_min_max_pow():
    def builtin_suite(a: int, b: int, x: float, y: float) -> float:
        p1: int = abs(a) + abs(b) + abs(True) + abs(False)
        p2: int = min(a, b, -10) + max(a, b, 10)
        p3: int = (2 ** 10) + ((-2) ** 3) + (0 ** 0)
        q1: float = abs(x) + min(x, y, a) + max(x, y, b)
        q2: float = (x ** 2) + (2.0 ** -3) + (abs(y) ** 0.5)
        return float(p1 + p2 + p3) + q1 + q2

    for opt in (True, False):
        fn = pywac.compile(builtin_suite, optimize=opt)
        for args in [(-5, 3, -4.0, 9.0), (0, 0, -0.0, 16.0), (12, -20, 1.5, -25.0)]:
            expected = builtin_suite(*args)
            actual = fn(*args)
            assert math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), (
                f"opt={opt} args={args}: expected {expected}, got {actual}"
            )

    # Single-argument list min / max
    @pywac.compile
    def list_extrema_int(arr: list[int]) -> list[int]:
        return [min(arr), max(arr)]

    @pywac.compile
    def list_extrema_float(arr: list[float]) -> list[float]:
        return [min(arr), max(arr)]

    assert list_extrema_int([7, -3, 42, 0, -19, 5]) == [-19, 42]
    assert list_extrema_float([1.5, -2.5, 9.0, 0.0]) == [-2.5, 9.0]

    # Augmented power (**=) + signed-zero edge cases
    @pywac.compile
    def aug_pow_int(x: int) -> int:
        x **= 4
        return x

    @pywac.compile
    def aug_pow_sqrt(x: float) -> float:
        x **= 0.5
        return x

    @pywac.compile
    def abs_float(x: float) -> float:
        return abs(x)

    assert aug_pow_int(-3) == 81
    res_sqrt = aug_pow_sqrt(-0.0)
    assert res_sqrt == 0.0 and math.copysign(1.0, res_sqrt) == 1.0
    res_abs = abs_float(-0.0)
    assert res_abs == 0.0 and math.copysign(1.0, res_abs) == 1.0


# =====================================================================
# 8. CLI Tool (build, inspect, bench, clear-cache)
# =====================================================================

def test_cli_commands():
    sample_code = (
        "import pywac\n\n"
        "@pywac.compile\n"
        "def fib(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_file = tmp_path / "sample.py"
        out_wasm = tmp_path / "fib.wasm"
        cache_dir = tmp_path / "cache"
        src_file.write_text(sample_code, encoding="utf-8")

        # 1. pywac build
        rc = cli_main([
            "build", str(src_file), "fib", "-o", str(out_wasm),
            "--cache", "--cache-dir", str(cache_dir),
        ])
        assert rc == 0
        assert out_wasm.is_file()
        assert out_wasm.read_bytes().startswith(WASM_HEADER)

        # 2. pywac inspect
        rc = cli_main([
            "inspect", str(src_file), "fib",
            "--cache", "--cache-dir", str(cache_dir),
        ])
        assert rc == 0

        # 3. pywac bench
        rc = cli_main([
            "bench", str(src_file), "fib", "--args", "18", "--repeats", "2",
        ])
        assert rc == 0

        # 4. pywac clear-cache
        rc = cli_main(["clear-cache", "--cache-dir", str(cache_dir)])
        assert rc == 0
        assert list(cache_dir.glob("*.wasm")) == []


# =====================================================================
# Standalone Runner (runs every test_* function without requiring pytest)
# =====================================================================

def _run_standalone() -> int:
    tests = [
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and inspect.isfunction(obj)
    ]
    passed = 0
    failed = 0
    print("=" * 68)
    print("pywac Full 9-Feature Verification Suite")
    print("=" * 68)
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
            failed += 1
    print("-" * 68)
    print(f"TOTAL: {passed} passed, {failed} failed")
    print("=" * 68)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_standalone())