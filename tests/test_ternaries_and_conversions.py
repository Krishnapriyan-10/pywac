"""Tests for nested ternaries, short-circuit safety, constant folding, and conversions."""

import math
import pytest

import pywac


@pytest.mark.parametrize("opt", [False, True])
def test_nested_ternaries(opt: bool):
    def classify(x: int) -> int:
        return -2 if x < -10 else (-1 if x < 0 else (0 if x == 0 else (1 if x < 10 else 2)))

    w_classify = pywac.compile(classify, optimize=opt)
    for x in (-20, -10, -1, 0, 1, 9, 10, 50):
        assert w_classify(x) == classify(x)


@pytest.mark.parametrize("opt", [False, True])
def test_ternary_short_circuit_safety(opt: bool):
    def safe_div(a: float, b: float) -> float:
        return 0.0 if b == 0.0 else a / b

    def safe_index(arr: list[int], i: int) -> int:
        return arr[i] if (i >= 0 and i < len(arr)) else -1

    def safe_sqrt(x: float) -> float:
        return x ** 0.5 if x >= 0.0 else -1.0

    w_div = pywac.compile(safe_div, optimize=opt)
    w_idx = pywac.compile(safe_index, optimize=opt)
    w_sqrt = pywac.compile(safe_sqrt, optimize=opt)

    assert w_div(10.0, 0.0) == 0.0
    assert w_div(10.0, -0.0) == 0.0
    assert w_div(10.0, 2.0) == 5.0

    assert w_idx([10, 20, 30], -1) == -1
    assert w_idx([10, 20, 30], 3) == -1
    assert w_idx([10, 20, 30], 1) == 20

    assert w_sqrt(-9.0) == -1.0
    assert w_sqrt(9.0) == 3.0


def test_ternary_constant_folding():
    def folded_ternary(x: int) -> int:
        a: int = x + 1 if True else 1 // 0
        b: int = 1 // 0 if False else x + 2
        c: int = 100 if (3 > 2 and 1 < 5) else 200
        d: int = 300 if 0.0 else 400
        return a + b + c + d

    w_opt = pywac.compile(folded_ternary, optimize=True)
    w_raw = pywac.compile(folded_ternary, optimize=False)

    assert w_opt(5) == folded_ternary(5)
    assert w_raw(5) == folded_ternary(5)
    assert w_opt.opt_stats is not None
    assert w_opt.opt_stats.dead_branches_removed >= 4
    assert len(w_opt.wasm_bytes) < len(w_raw.wasm_bytes)


@pytest.mark.parametrize("opt", [False, True])
def test_list_returning_ternary(opt: bool):
    def pick_list(flag: bool, a: list[int], b: list[int]) -> list[int]:
        return a if flag else b

    def pick_fresh_list(n: int) -> list[int]:
        return [1] * n if n > 0 else [0] * 0

    w_pick = pywac.compile(pick_list, optimize=opt)
    w_fresh = pywac.compile(pick_fresh_list, optimize=opt)

    assert w_pick(True, [1, 2], [3, 4, 5]) == [1, 2]
    assert w_pick(False, [1, 2], [3, 4, 5]) == [3, 4, 5]
    assert w_fresh(3) == [1, 1, 1]
    assert w_fresh(0) == []


@pytest.mark.parametrize("opt", [False, True])
def test_conversions_int_float_bool(opt: bool):
    def to_int_f(x: float) -> int:
        return int(x)

    def to_int_b(x: bool) -> int:
        return int(x)

    def to_float_i(x: int) -> float:
        return float(x)

    def to_float_b(x: bool) -> float:
        return float(x)

    def to_bool_i(x: int) -> bool:
        return bool(x)

    def to_bool_f(x: float) -> bool:
        return bool(x)

    def to_bool_list(xs: list[int]) -> bool:
        return bool(xs)

    w_if = pywac.compile(to_int_f, optimize=opt)
    w_ib = pywac.compile(to_int_b, optimize=opt)
    w_fi = pywac.compile(to_float_i, optimize=opt)
    w_fb = pywac.compile(to_float_b, optimize=opt)
    w_bi = pywac.compile(to_bool_i, optimize=opt)
    w_bf = pywac.compile(to_bool_f, optimize=opt)
    w_bl = pywac.compile(to_bool_list, optimize=opt)

    # int conversions
    assert w_if(3.9) == 3
    assert w_if(-3.9) == -3
    assert w_if(-0.0) == 0
    assert w_ib(True) == 1
    assert w_ib(False) == 0
    with pytest.raises(ValueError):
        w_if(float("nan"))

    # float conversions
    assert w_fi(42) == 42.0 and isinstance(w_fi(42), float)
    assert w_fb(True) == 1.0 and isinstance(w_fb(True), float)
    assert w_fb(False) == 0.0 and isinstance(w_fb(False), float)

    # bool conversions including -0.0, nan, inf, list
    assert w_bi(0) is False
    assert w_bi(1) is True
    assert w_bi(-5) is True

    assert w_bf(0.0) is False
    assert w_bf(-0.0) is False
    assert w_bf(0.1) is True
    assert w_bf(-0.1) is True
    assert w_bf(float("nan")) is True
    assert w_bf(float("inf")) is True
    assert w_bf(float("-inf")) is True

    assert w_bl([]) is False
    assert w_bl([0]) is True
    assert w_bl([1, 2, 3]) is True
