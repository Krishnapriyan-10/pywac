"""End-to-end tests for showcase parity, .wasm export headers, and disk cache."""

import array
import importlib.util
import math
from pathlib import Path
import sys

import pywac
from pywac.backend.opcodes import WASM_HEADER

REPO_ROOT = Path(__file__).resolve().parent.parent
SHOWCASE_PATH = REPO_ROOT / "examples" / "showcase.py"


def _load_showcase():
    spec = importlib.util.spec_from_file_location("_pytest_pywac_showcase", SHOWCASE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_showcase_parity():
    showcase = _load_showcase()

    # 1. Particle simulator
    w_step = pywac.compile(showcase.step_particles)
    init_state = showcase._make_initial_particles(16, 10.0)
    py_state = showcase.step_particles(list(init_state), 40, 0.05, 10.0)
    w_state = w_step(list(init_state), 40, 0.05, 10.0)
    assert max(abs(a - b) for a, b in zip(py_state, w_state)) < 1e-12

    # 2. Pi estimation
    w_pi = pywac.compile(showcase.estimate_pi)
    assert math.isclose(w_pi(20_000), showcase.estimate_pi(20_000), rel_tol=1e-12)

    # 3. Prime counting
    w_primes = pywac.compile(showcase.count_primes)
    assert w_primes(2_000) == showcase.count_primes(2_000)

    # 4. Moving average with array('d') buffer
    w_ma = pywac.compile(showcase.moving_average)
    sig = [math.sin(i * 0.1) for i in range(500)]
    buf = array.array("d", sig)
    py_ma = showcase.moving_average(sig, 15)
    w_ma_res = w_ma(buf, 15)
    assert max(abs(a - b) for a, b in zip(py_ma, w_ma_res)) < 1e-12

    # 5. Monthly loan payment
    w_pay = pywac.compile(showcase.monthly_payment)
    assert math.isclose(
        w_pay(250_000.0, 6.5, 360),
        showcase.monthly_payment(250_000.0, 6.5, 360),
        rel_tol=1e-12,
    )


def test_standalone_wasm_export_header():
    showcase = _load_showcase()
    for fn in (showcase.step_particles, showcase.estimate_pi, showcase.count_primes):
        wasm_bytes = pywac.compile_to_wasm(fn, optimize=True)
        assert isinstance(wasm_bytes, bytes)
        assert len(wasm_bytes) > 8
        assert wasm_bytes[:8] == WASM_HEADER
        assert wasm_bytes[:4] == b"\x00asm"
        assert wasm_bytes[4:8] == b"\x01\x00\x00\x00"


def test_disk_cache_cold_vs_warm(tmp_path: Path):
    def poly(x: int) -> int:
        return x * x + 3 * x + 7

    # Cold compile (miss)
    cold = pywac.compile(poly, cache=True, cache_dir=tmp_path)
    assert cold.cache_enabled is True
    assert cold.cache_hit is False
    assert cold(5) == poly(5)
    assert len(list(tmp_path.glob("*.wasm"))) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1

    # Warm compile (hit)
    warm = pywac.compile(poly, cache=True, cache_dir=tmp_path)
    assert warm.cache_enabled is True
    assert warm.cache_hit is True
    assert warm(5) == poly(5)
    assert warm.wasm_bytes == cold.wasm_bytes
    assert "Hit (loaded from disk)" in pywac.explain(warm)

    # Different optimize setting should miss and create a separate entry
    warm_unopt = pywac.compile(poly, optimize=False, cache=True, cache_dir=tmp_path)
    assert warm_unopt.cache_hit is False
    assert warm_unopt(5) == poly(5)
    assert len(list(tmp_path.glob("*.wasm"))) == 2

    # Cleanup
    removed = pywac.clear_cache(cache_dir=tmp_path)
    assert removed == 4
    assert list(tmp_path.glob("*.wasm")) == []
