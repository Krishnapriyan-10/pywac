"""Domain showcase proving pywac across physics, math, signals, finance, and safety."""

import array
import math

import pywac
from pywac.backend.opcodes import WASM_HEADER


# =====================================================================
# 1. Physics: 2D Elastic Particle Simulator (multi-function + list[float])
# =====================================================================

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
    """Steps n particles packed as [x0, y0, vx0, vy0, ...] inside a [0, box] square."""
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


# =====================================================================
# 2. Calculus / Numerical Sum: Pi via Quarter-Circle Midpoint Integration
# =====================================================================

def estimate_pi(n: int) -> float:
    """Integrates 4 * sqrt(1 - x^2) on [0, 1] using n midpoints."""
    total: float = 0.0
    dx: float = 1.0 / float(n)
    for i in range(n):
        x: float = (float(i) + 0.5) * dx
        total += (1.0 - x * x) ** 0.5
    return 4.0 * total * dx


# =====================================================================
# 3. Number Theory: Prime Counter (helper call + ** 0.5 + % + break)
# =====================================================================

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


# =====================================================================
# 4. Signal Processing: O(n) Sliding Moving Average (fast buffer input)
# =====================================================================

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


# =====================================================================
# 5. Finance: Monthly Loan Amortization (negative integer exponent **)
# =====================================================================

def monthly_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    if months <= 0:
        return 0.0
    r: float = annual_rate_pct / 100.0 / 12.0
    if r == 0.0:
        return principal / float(months)
    denom: float = 1.0 - (1.0 + r) ** (-months)
    return principal * r / denom


def _make_initial_particles(n: int, box: float) -> list[float]:
    state: list[float] = []
    for i in range(n):
        x = ((i * 37 + 13) % 97) / 97.0 * box
        y = ((i * 61 + 29) % 97) / 97.0 * box
        vx = (((i * 29) % 19) - 9) * 0.35 + (0.2 if i % 2 == 0 else -0.2)
        vy = (((i * 43) % 19) - 9) * 0.35 + (0.2 if i % 3 == 0 else -0.2)
        state.extend((x, y, vx, vy))
    return state


def main() -> None:
    print("=" * 66)
    print("pywac Multi-Domain Proof-of-Work Showcase")
    print("=" * 66)

    # 1. Particle simulator
    w_step = pywac.compile(step_particles)
    init_state = _make_initial_particles(50, 10.0)
    py_state = step_particles(list(init_state), 200, 0.05, 10.0)
    w_state = w_step(list(init_state), 200, 0.05, 10.0)
    max_diff = max(abs(a - b) for a, b in zip(py_state, w_state))
    assert max_diff < 1e-12, f"Particle mismatch: {max_diff}"
    print(f"[PASS] Physics (Particle Sim)   : 50 particles x 200 steps (max diff {max_diff:.2e})")

    # 2. Pi integration
    w_pi = pywac.compile(estimate_pi)
    py_pi = estimate_pi(100_000)
    wac_pi = w_pi(100_000)
    assert math.isclose(py_pi, wac_pi, rel_tol=1e-12)
    print(f"[PASS] Calculus (Pi Integral)   : {wac_pi:.10f} (error vs math.pi: {abs(wac_pi - math.pi):.2e})")

    # 3. Prime counting (with helper discovery)
    w_primes = pywac.compile(count_primes)
    py_p = count_primes(20_000)
    wac_p = w_primes(20_000)
    assert py_p == wac_p == 2262
    print(f"[PASS] Number Theory (Primes)   : {wac_p} primes <= 20,000")

    # 4. Signal moving average (fast array.array buffer input)
    w_ma = pywac.compile(moving_average)
    signal_list = [math.sin(i * 0.05) + 0.2 * math.cos(i * 0.3) for i in range(10_000)]
    signal_buf = array.array("d", signal_list)
    py_ma = moving_average(signal_list, 25)
    wac_ma = w_ma(signal_buf, 25)
    ma_diff = max(abs(a - b) for a, b in zip(py_ma, wac_ma))
    assert ma_diff < 1e-12, f"Moving average mismatch: {ma_diff}"
    print(f"[PASS] Signals (Moving Average) : 10,000 float64 buffer samples (max diff {ma_diff:.2e})")

    # 5. Financial math (negative exponent **)
    w_pay = pywac.compile(monthly_payment)
    py_pay = monthly_payment(250_000.0, 6.5, 360)
    wac_pay = w_pay(250_000.0, 6.5, 360)
    assert math.isclose(py_pay, wac_pay, rel_tol=1e-12)
    print(f"[PASS] Finance (Loan Payment)   : {wac_pay:.2f} / month (exact match)")

    # 6. Exception safety + standalone .wasm export
    try:
        w_pi(0)
        raise AssertionError("Expected ZeroDivisionError")
    except ZeroDivisionError:
        pass

    wasm_bytes = pywac.compile_to_wasm(estimate_pi)
    assert wasm_bytes.startswith(WASM_HEADER)
    print(f"[PASS] Safety & Export          : ZeroDivisionError caught, {len(wasm_bytes)}B standalone .wasm")
    print("=" * 66)


if __name__ == "__main__":
    main()