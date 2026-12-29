"""Tests for int->float promotion, aug assigns, mixed comparisons, and optimizer safety."""

import copy
import math
import pytest

import pywac


def _takes_float(x: float) -> float:
    return x * 2.0 + 0.5


def test_int_to_float_promotion():
    def promo(a: int, b: float) -> float:
        x: float = a + b
        y: float = b - a
        z: float = a * b
        w: float = _takes_float(a)
        return x + y + z + w

    w_opt = pywac.compile(promo, optimize=True)
    w_raw = pywac.compile(promo, optimize=False)

    for a, b in [(0, 1.5), (-7, 2.25), (100, -0.5)]:
        expected = promo(a, b)
        assert math.isclose(w_opt(a, b), expected, rel_tol=1e-12)
        assert math.isclose(w_raw(a, b), expected, rel_tol=1e-12)


@pytest.mark.parametrize("opt", [False, True])
def test_augmented_assignments_scalar_and_list(opt: bool):
    def aug_suite(xs: list[float], ints: list[int], n: int) -> float:
        acc_f: float = 1.0
        acc_f += n
        acc_f -= 2
        acc_f *= 3
        acc_f /= 2
        acc_f **= 2

        acc_i: int = n
        acc_i += 0
        acc_i -= 0
        acc_i *= 1
        acc_i //= 1
        acc_i **= 1
        acc_i += 5
        acc_i %= 7

        xs[0] += n
        xs[1] *= 2.0
        xs[2] /= 4.0
        ints[0] += 3
        ints[1] //= 2
        return acc_f + float(acc_i) + xs[0] + xs[1] + xs[2] + float(ints[0] + ints[1])

    w_fn = pywac.compile(aug_suite, optimize=opt)
    xs = [1.0, 2.0, 8.0]
    ints = [10, 9]
    expected = aug_suite(copy.deepcopy(xs), copy.deepcopy(ints), 4)
    actual = w_fn(copy.deepcopy(xs), copy.deepcopy(ints), 4)
    assert math.isclose(actual, expected, rel_tol=1e-12)


@pytest.mark.parametrize("opt", [False, True])
def test_mixed_comparisons_exact_f64_integer_range(opt: bool):
    def cmp_all(i: int, f: float) -> list[int]:
        out: list[int] = [0] * 6
        out[0] = 1 if i == f else 0
        out[1] = 1 if i != f else 0
        out[2] = 1 if i < f else 0
        out[3] = 1 if i <= f else 0
        out[4] = 1 if f > i else 0
        out[5] = 1 if f >= i else 0
        return out

    w_cmp = pywac.compile(cmp_all, optimize=opt)
    max_exact = 1 << 53
    cases = [
        (0, 0.0),
        (0, -0.0),
        (42, 42.0),
        (42, 42.5),
        (-42, -42.5),
        (max_exact, float(max_exact)),
        (max_exact - 1, float(max_exact)),
        (-max_exact, float(-max_exact)),
        (-max_exact, float(-(max_exact - 1))),
    ]
    for i, f in cases:
        assert w_cmp(i, f) == cmp_all(i, f), f"mismatch for ({i}, {f}) opt={opt}"


def test_optimizer_parity_with_deepcopy_lists():
    def mutate_and_score(xs: list[int], ys: list[float], scale: int) -> list[float]:
        n: int = len(xs)
        out: list[float] = [0.0] * n
        c: int = (2 + 3) * (4 - 1)
        for i in range(n):
            v: int = (xs[i] * 1) + 0
            xs[i] = v + (c if i % 2 == 0 else 0)
            ys[i] += float(xs[i]) * 0.5
            ys[i] *= float(scale) if (True and scale > 0) else 1.0
            out[i] = ys[i] + (0.0 if False else 1.0)
        return out

    w_opt = pywac.compile(mutate_and_score, optimize=True)
    w_raw = pywac.compile(mutate_and_score, optimize=False)

    xs_src = [1, -2, 3, 4, -5, 6]
    ys_src = [0.5, 1.5, -2.0, 3.25, 4.75, 0.0]

    for scale in (-1, 0, 1, 3):
        py_res = mutate_and_score(copy.deepcopy(xs_src), copy.deepcopy(ys_src), scale)
        opt_res = w_opt(copy.deepcopy(xs_src), copy.deepcopy(ys_src), scale)
        raw_res = w_raw(copy.deepcopy(xs_src), copy.deepcopy(ys_src), scale)

        assert len(opt_res) == len(py_res) == len(raw_res)
        for a, b, c in zip(py_res, opt_res, raw_res):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(a, c, rel_tol=1e-12, abs_tol=1e-12)


def test_optimizer_does_not_fold_float_identities_unsafely():
    def float_add_zero(x: float) -> float:
        return x + 0.0

    def float_mul_zero(x: float) -> float:
        return x * 0.0

    w_add = pywac.compile(float_add_zero, optimize=True)
    w_mul = pywac.compile(float_mul_zero, optimize=True)

    # -0.0 + 0.0 == +0.0 (IEEE 754)
    res_add = w_add(-0.0)
    assert res_add == 0.0 and math.copysign(1.0, res_add) > 0.0

    # nan * 0.0 == nan (must not be folded to 0.0)
    assert math.isnan(w_mul(float("nan")))
