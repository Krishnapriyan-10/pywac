"""Tests for core scalar/list types, buffers, control flow, recursion, and helpers."""

import array
import math
import pytest

import pywac


def _helper_add_mul(a: int, b: int, c: int) -> int:
    return a + b * c


def _helper_scale_list(xs: list[float], factor: float) -> list[float]:
    n: int = len(xs)
    out: list[float] = [0.0] * n
    for i in range(n):
        out[i] = xs[i] * factor
    return out


def _helper_even(n: int) -> bool:
    if n == 0:
        return True
    return _helper_odd(n - 1)


def _helper_odd(n: int) -> bool:
    if n == 0:
        return False
    return _helper_even(n - 1)


def test_scalar_types_roundtrip():
    @pywac.compile
    def scalar_mix(a: int, b: float, c: bool) -> float:
        flag: bool = not c
        x: int = a + (1 if flag else -1)
        return float(x) + b

    assert scalar_mix(10, 2.5, False) == 13.5
    assert scalar_mix(10, 2.5, True) == 11.5
    assert scalar_mix(-5, -0.5, True) == -6.5


def test_list_int_and_list_float_operations():
    @pywac.compile
    def transform_ints(xs: list[int]) -> list[int]:
        n: int = len(xs)
        out: list[int] = [0] * n
        for i in range(n):
            out[i] = xs[i] * 2 - xs[-1 - i]
        return out

    @pywac.compile
    def transform_floats(xs: list[float]) -> list[float]:
        n: int = len(xs)
        out: list[float] = [0.0] * n
        for i in range(n):
            out[i] = xs[i] + float(i) * 0.5
        return out

    @pywac.compile
    def literal_lists(a: int, b: int) -> list[int]:
        xs: list[int] = [a, b, a + b, a - b]
        return xs

    assert transform_ints([1, 2, 3, 4]) == [-2, 1, 4, 7]
    assert transform_floats([1.0, 2.0, 3.0]) == [1.0, 2.5, 4.0]
    assert literal_lists(10, 3) == [10, 3, 13, 7]


def test_array_repeat_negative_and_zero_length():
    @pywac.compile
    def make_ints(n: int) -> list[int]:
        return [7] * n

    @pywac.compile
    def make_floats(n: int) -> list[float]:
        return [1.5] * n

    assert make_ints(0) == []
    assert make_ints(-5) == []
    assert make_ints(3) == [7, 7, 7]
    assert make_floats(0) == []
    assert make_floats(-1) == []
    assert make_floats(2) == [1.5, 1.5]


def test_array_d_and_memoryview_buffers():
    @pywac.compile
    def sum_f64(xs: list[float]) -> float:
        total: float = 0.0
        for i in range(len(xs)):
            total += xs[i]
        return total

    @pywac.compile
    def sum_i64(xs: list[int]) -> int:
        total: int = 0
        for i in range(len(xs)):
            total += xs[i]
        return total

    arr_d = array.array("d", [0.25, -1.5, 3.25, 8.0])
    mv_d = memoryview(arr_d)
    assert math.isclose(sum_f64(arr_d), 10.0, rel_tol=1e-12)
    assert math.isclose(sum_f64(mv_d), 10.0, rel_tol=1e-12)

    arr_q = array.array("q", [-10, 20, 30])
    mv_q = memoryview(arr_q)
    assert sum_i64(arr_q) == 40
    assert sum_i64(mv_q) == 40

    # Non-64-bit buffer formats convert cleanly
    arr_f = array.array("f", [1.0, 2.5, 3.5])
    assert math.isclose(sum_f64(arr_f), 7.0, rel_tol=1e-6)
    arr_i = array.array("i", [1, -2, 3])
    assert sum_i64(arr_i) == 2

    # Incompatible buffer format rejected
    with pytest.raises(TypeError):
        sum_i64(arr_d)

    # 2D memoryview rejected
    mv_2d = memoryview(bytearray(8)).cast("B", shape=(2, 4))
    try:
        with pytest.raises(TypeError):
            sum_i64(mv_2d)
    finally:
        mv_2d.release()


def test_control_flow_range_while_break_continue():
    @pywac.compile
    def loop_mix(n: int) -> int:
        acc: int = 0
        for i in range(n, 0, -2):
            if i == 4:
                continue
            if i < 2:
                break
            acc += i
        j: int = 0
        while j < n:
            j += 1
            if j % 3 == 0:
                continue
            if j > 7:
                break
            acc += j
        return acc

    def py_loop_mix(n: int) -> int:
        acc = 0
        for i in range(n, 0, -2):
            if i == 4:
                continue
            if i < 2:
                break
            acc += i
        j = 0
        while j < n:
            j += 1
            if j % 3 == 0:
                continue
            if j > 7:
                break
            acc += j
        return acc

    for n in (0, 1, 5, 10, 20):
        assert loop_mix(n) == py_loop_mix(n)


def test_recursion_and_helper_calls():
    @pywac.compile
    def fact(n: int) -> int:
        if n <= 1:
            return 1
        return n * fact(n - 1)

    @pywac.compile
    def call_helpers(xs: list[float], a: int, b: int) -> float:
        scaled: list[float] = _helper_scale_list(xs, float(_helper_add_mul(a, b, 2)))
        total: float = 0.0
        for i in range(len(scaled)):
            total += scaled[i]
        return total

    assert fact(0) == 1
    assert fact(10) == math.factorial(10)
    assert math.isclose(call_helpers([1.0, 2.0, 3.0], 1, 2), 30.0, rel_tol=1e-12)

    compiled_even = pywac.compile(_helper_even)
    assert compiled_even(0) is True
    assert compiled_even(11) is False
    assert compiled_even(18) is True
