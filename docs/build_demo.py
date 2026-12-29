"""Exports standalone .wasm modules from examples/showcase.py for the GitHub Pages demo."""

import importlib.util
from pathlib import Path
import sys

import pywac

ROOT = Path(__file__).resolve().parent.parent
SHOWCASE_PATH = ROOT / "examples" / "showcase.py"
OUT_DIR = Path(__file__).resolve().parent / "wasm"


def _load_showcase():
    spec = importlib.util.spec_from_file_location("_pywac_showcase", SHOWCASE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {SHOWCASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    showcase = _load_showcase()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    targets = [
        ("step_particles", showcase.step_particles),
        ("estimate_pi", showcase.estimate_pi),
        ("count_primes", showcase.count_primes),
    ]

    for name, fn in targets:
        wasm_bytes = pywac.compile_to_wasm(fn, optimize=True)
        out_file = OUT_DIR / f"{name}.wasm"
        out_file.write_bytes(wasm_bytes)
        print(f"Exported {name}.wasm ({len(wasm_bytes)} bytes) -> {out_file}")


if __name__ == "__main__":
    main()