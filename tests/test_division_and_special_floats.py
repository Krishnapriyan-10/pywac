"""Tests for true division, augmented division, int/int -> float, and special floats."""

import math
import pytest

import pywac


def _is_neg_zero(x: float) -> bool:
    return x == 0.0 and math.copysign(1.0, x) < 0.0


def _is_pos_zero(x: float) -> bool:
    return x == 0.0 and math.copysign(1.0, x) > 0.0


@pytest.mark.parametrize("opt", [False, True])
def test_float_division_and_zero_traps(opt: bool):
    def div_ff(a: float, b: float) -> float:
        return a / b

    def div_ii(a: int, b: int) -> float:
        return a / b

    def div_if(a: int, b: float) -> float:
        return a / b

    def div_fi(a: float, b: int) -> float:
        return a / b

    w_ff = pywac.compile(div_ff, optimize=opt)
    w_ii = pywac.compile(div_ii, optimize=opt)
    w_if = pywac.compile(div_if, optimize=opt)
    w_fi = pywac.compile(div_fi, optimize=opt)

    assert w_ff(7.0, 2.0) == 3.5
    assert w_ii(7, 2) == 3.5
    assert isinstance(w_ii(6, 2), float)
    assert w_ii(6, 2) == 3.0
    assert w_if(7, 2.0) == 3.5
    assert w_fi(7.0, 2) == 3.5

    # Zero division traps on 0, 0.0, and -0.0
    for zero in (0.0, -0.0):
        with pytest.raises(ZeroDivisionError):
            w_ff(1.0, zero)
        with pytest.raises(ZeroDivisionError):
            w_ff(0.0, zero)
        with pytest.raises(ZeroDivisionError):
            w_ff(-1.0, zero)
        with pytest.raises(ZeroDivisionError):
            w_if(5, zero)

    with pytest.raises(ZeroDivisionError):
        w_ii(5, 0)
    with pytest.raises(ZeroDivisionError):
        w_ii(0, 0)
    with pytest.raises(ZeroDivisionError):
        w_fi(5.0, 0)


@pytest.mark.parametrize("opt", [False, True])
def test_aug_div_local_and_array_element(opt: bool):
    def aug_div_local(x: float, b: float) -> float:
        x /= b
        return x

    def aug_div_local_int_rhs(x: float, b: int) -> float:
        x /= b
        return x

    def aug_div_arr(arr: list[float], i: int, b: float) -> list[float]:
        arr[i] /= b
        return arr

    w_local = pywac.compile(aug_div_local, optimize=opt)
    w_local_i = pywac.compile(aug_div_local_int_rhs, optimize=opt)
    w_arr = pywac.compile(aug_div_arr, optimize=opt)

    assert w_local(9.0, 4.0) == 2.25
    assert w_local_i(9.0, 4) == 2.25
    assert w_arr([10.0, 20.0, 30.0], 1, 4.0) == [10.0, 5.0, 30.0]

    for zero in (0.0, -0.0):
        with pytest.raises(ZeroDivisionError):
            w_local(1.0, zero)
        with pytest.raises(ZeroDivisionError):
            w_arr([1.0, 2.0], 0, zero)

    with pytest.raises(ZeroDivisionError):
        w_local_i(1.0, 0)

    with pytest.raises(IndexError):
        w_arr([1.0, 2.0], 5, 2.0)


@pytest.mark.parametrize("opt", [False, True])
def test_constant_int_div_zero_still_traps(opt: bool):
    def const_div_zero() -> float:
        return 1 / 0

    def const_div_neg_zero() -> float:
        return 1.0 / -0.0

    w_cz = pywac.compile(const_div_zero, optimize=opt)
    w_cnz = pywac.compile(const_div_neg_zero, optimize=opt)

    with pytest.raises(ZeroDivisionError):
        w_cz()
    with pytest.raises(ZeroDivisionError):
        w_cnz()


@pytest.mark.parametrize("opt", [False, True])
def test_special_floats_neg_zero_nan_inf(opt: bool):
    def identity_f(x: float) -> float:
        return x

    def negate_f(x: float) -> float:
        return -x

    def div_f(a: float, b: float) -> float:
        return a / b

    def const_neg_zero() -> float:
        return -0.0

    w_id = pywac.compile(identity_f, optimize=opt)
    w_neg = pywac.compile(negate_f, optimize=opt)
    w_div = pywac.compile(div_f, optimize=opt)
    w_cnz = pywac.compile(const_neg_zero, optimize=opt)

    # -0.0 preserved
    assert _is_neg_zero(w_id(-0.0))
    assert _is_pos_zero(w_id(0.0))
    assert _is_neg_zero(w_neg(0.0))
    assert _is_pos_zero(w_neg(-0.0))
    assert _is_neg_zero(w_cnz())
    assert _is_neg_zero(w_div(-0.0, 2.0))
    assert _is_neg_zero(w_div(0.0, -2.0))
    assert _is_neg_zero(w_div(1.0, float("-inf")))
    assert _is_pos_zero(w_div(1.0, float("inf")))

    # NaN preserved
    nan = float("nan")
    assert math.isnan(w_id(nan))
    assert math.isnan(w_neg(nan))
    assert math.isnan(w_div(nan, 2.0))
    assert math.isnan(w_div(float("inf"), float("inf")))

    # Inf preserved
    pos_inf = float("inf")
    neg_inf = float("-inf")
    assert math.isinf(w_id(pos_inf)) and w_id(pos_inf) > 0
    assert math.isinf(w_id(neg_inf)) and w_id(neg_inf) < 0
    assert w_neg(pos_inf) == neg_inf
    assert w_div(pos_inf, -2.0) == neg_inf
