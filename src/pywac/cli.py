"""Command-line interface for pywac (build, inspect, bench, clear-cache)."""

import argparse
import ast
import copy
import gc
import importlib.util
import inspect
import math
from pathlib import Path
import sys
import time
import tracemalloc
from types import ModuleType
from typing import Any, Callable

import pywac


def _load_module(filepath: Path) -> ModuleType:
    """Dynamically loads a Python file as a module."""
    resolved = filepath.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    module_name = f"_pywac_cli_{resolved.stem}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from: {filepath}")

    module = importlib.util.module_from_spec(spec)
    parent_dir = str(resolved.parent)
    added_path = parent_dir not in sys.path
    if added_path:
        sys.path.insert(0, parent_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if added_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)

    return module


def _is_pywac_wrapper(obj: object) -> bool:
    return callable(obj) and hasattr(obj, "wasm_bytes") and hasattr(obj, "_checked")


def _discover_candidates(module: ModuleType) -> list[str]:
    """Lists top-level functions (plain or @pywac.compile) defined inside module."""
    names: list[str] = []
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if _is_pywac_wrapper(obj):
            py_fn = getattr(obj, "py_func", None)
            if py_fn is None or getattr(py_fn, "__module__", None) == module.__name__:
                names.append(name)
        elif inspect.isfunction(obj) and obj.__module__ == module.__name__:
            names.append(name)
    return names


def _resolve_target(
    filepath: Path, func_name: str | None
) -> tuple[ModuleType, str, Callable, Any]:
    """Returns (module, name, pure_python_func, raw_module_attr)."""
    module = _load_module(filepath)

    if func_name is None:
        candidates = _discover_candidates(module)
        if len(candidates) == 1:
            func_name = candidates[0]
        elif not candidates:
            raise ValueError(f"No functions found in '{filepath}'.")
        else:
            listed = ", ".join(candidates)
            raise ValueError(
                f"Multiple functions found in '{filepath}': {listed}. "
                "Specify which function to target."
            )

    if not hasattr(module, func_name):
        candidates = _discover_candidates(module)
        hint = f" Available: {', '.join(candidates)}" if candidates else ""
        raise AttributeError(f"Function '{func_name}' not found in '{filepath}'.{hint}")

    raw_attr = getattr(module, func_name)
    if _is_pywac_wrapper(raw_attr):
        py_fn = getattr(raw_attr, "py_func", None)
        if py_fn is None:
            raise TypeError(f"'{func_name}' has no underlying Python function.")
        return module, func_name, py_fn, raw_attr

    if not inspect.isfunction(raw_attr):
        raise TypeError(f"'{func_name}' in '{filepath}' is not a Python function.")

    return module, func_name, raw_attr, raw_attr


def _parse_cli_args(raw_args: list[str]) -> tuple[Any, ...]:
    """Safely parses CLI argument strings into Python literals."""
    parsed: list[Any] = []
    for item in raw_args:
        try:
            parsed.append(ast.literal_eval(item))
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                f"Could not parse argument {item!r} as a Python literal "
                "(expected int, float, bool, or list)."
            ) from exc
    return tuple(parsed)


def _values_equal(expected: Any, actual: Any) -> bool:
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, float):
        if math.isnan(expected):
            return math.isnan(actual)
        if math.isinf(expected) or math.isinf(actual):
            return (
                math.isinf(expected)
                and math.isinf(actual)
                and math.copysign(1.0, expected) == math.copysign(1.0, actual)
            )
        if expected == 0.0 and actual == 0.0:
            return math.copysign(1.0, expected) == math.copysign(1.0, actual)
        return math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            _values_equal(a, b) for a, b in zip(expected, actual)
        )
    return expected == actual


def _measure_run(
    fn: Callable, args: tuple[Any, ...], *, is_pywac: bool, repeats: int
) -> tuple[Any, float, int]:
    """Measures isolated peak RAM and average execution time."""
    gc.collect()
    tracemalloc.start()
    result = fn(*copy.deepcopy(args))
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram = py_peak + (getattr(fn, "last_memory_bytes", 0) if is_pywac else 0)

    call_sets = [copy.deepcopy(args) for _ in range(repeats)]
    t0 = time.perf_counter()
    for call_args in call_sets:
        fn(*call_args)
    avg_time = (time.perf_counter() - t0) / repeats

    return result, avg_time, peak_ram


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


def _cmd_build(args: argparse.Namespace) -> int:
    filepath = Path(args.file)
    _, name, py_fn, _ = _resolve_target(filepath, args.func)
    optimize = not args.no_opt

    t0 = time.perf_counter()
    wasm_bytes = pywac.compile_to_wasm(
        py_fn, optimize=optimize, cache=args.cache, cache_dir=args.cache_dir
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_path = Path(args.output) if args.output else Path(f"{name}.wasm")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(wasm_bytes)

    opt_label = "optimized" if optimize else "unoptimized"
    print(f"Built {name} -> {out_path} ({len(wasm_bytes)} bytes, {opt_label}, {elapsed_ms:.2f} ms)")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    filepath = Path(args.file)
    _, _, py_fn, _ = _resolve_target(filepath, args.func)
    compiled = pywac.compile(
        py_fn, optimize=not args.no_opt, cache=args.cache, cache_dir=args.cache_dir
    )
    print(pywac.explain(compiled))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")

    filepath = Path(args.file)
    module, name, py_fn, _ = _resolve_target(filepath, args.func)
    call_args = _parse_cli_args(args.args)
    optimize = not args.no_opt

    t0 = time.perf_counter()
    compiled = pywac.compile(
        py_fn, optimize=optimize, cache=args.cache, cache_dir=args.cache_dir
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Temporarily restore pure Python functions on the module so recursive/helper
    # calls stay 100% inside CPython during the reference benchmark.
    swapped: dict[str, Any] = {}
    for attr_name, attr_val in list(vars(module).items()):
        if _is_pywac_wrapper(attr_val) and getattr(attr_val, "py_func", None) is not None:
            swapped[attr_name] = attr_val
            setattr(module, attr_name, attr_val.py_func)

    try:
        py_res, py_time, py_ram = _measure_run(
            py_fn, call_args, is_pywac=False, repeats=args.repeats
        )
    finally:
        for attr_name, orig_val in swapped.items():
            setattr(module, attr_name, orig_val)

    wac_res, wac_time, wac_ram = _measure_run(
        compiled, call_args, is_pywac=True, repeats=args.repeats
    )

    if not _values_equal(py_res, wac_res):
        raise AssertionError(
            f"Output mismatch! CPython returned {py_res!r}, pywac returned {wac_res!r}"
        )

    speed_ratio = py_time / wac_time if wac_time > 0 else float("inf")
    speed_verdict = (
        f"{speed_ratio:.1f}x faster"
        if speed_ratio >= 1.0
        else f"{1.0 / speed_ratio:.1f}x slower (CPython wins)"
    )

    if py_ram > 0:
        ram_pct = (1.0 - wac_ram / py_ram) * 100.0
        ram_verdict = (
            f"{ram_pct:.1f}% less RAM"
            if ram_pct >= 0
            else f"{abs(ram_pct):.1f}% more RAM"
        )
    else:
        ram_verdict = "n/a"

    res_preview = repr(wac_res)
    if len(res_preview) > 60:
        res_preview = res_preview[:57] + "..."

    print(f"=== pywac benchmark: {name} ===")
    print(f"Args         : {call_args}")
    print(f"Verified     : PASS (result = {res_preview})")
    print(f"Compile Time : {compile_ms:.2f} ms ({len(compiled.wasm_bytes)} bytes .wasm)")
    print(f"Repeats      : {args.repeats}")
    print("-" * 56)
    print(f"CPython      : {_fmt_time(py_time):<12} | Peak RAM : {_fmt_ram(py_ram)}")
    print(f"pywac        : {_fmt_time(wac_time):<12} | Peak RAM : {_fmt_ram(wac_ram)}")
    print("-" * 56)
    print(f"Speed        : {speed_verdict}")
    print(f"Memory       : {ram_verdict}")
    return 0


def _cmd_clear_cache(args: argparse.Namespace) -> int:
    removed = pywac.clear_cache(cache_dir=args.cache_dir)
    print(f"Cleared {removed} cached file(s).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pywac",
        description="Compile, inspect, and benchmark statically typed Python functions via WebAssembly.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pywac build
    p_build = sub.add_parser("build", help="Compile a Python function to a standalone .wasm file.")
    p_build.add_argument("file", help="Path to the Python source file.")
    p_build.add_argument("func", nargs="?", default=None, help="Function name (optional if file has only one).")
    p_build.add_argument("-o", "--output", default=None, help="Output .wasm path (default: <func>.wasm).")
    p_build.add_argument("--no-opt", action="store_true", help="Disable AST optimization passes.")
    p_build.add_argument("--cache", action="store_true", help="Use persistent disk cache.")
    p_build.add_argument("--cache-dir", default=None, help="Custom cache directory.")
    p_build.set_defaults(handler=_cmd_build)

    # pywac inspect
    p_inspect = sub.add_parser("inspect", help="Print a compilation and optimization report.")
    p_inspect.add_argument("file", help="Path to the Python source file.")
    p_inspect.add_argument("func", nargs="?", default=None, help="Function name (optional if file has only one).")
    p_inspect.add_argument("--no-opt", action="store_true", help="Disable AST optimization passes.")
    p_inspect.add_argument("--cache", action="store_true", help="Use persistent disk cache.")
    p_inspect.add_argument("--cache-dir", default=None, help="Custom cache directory.")
    p_inspect.set_defaults(handler=_cmd_inspect)

    # pywac bench
    p_bench = sub.add_parser("bench", help="Benchmark CPython vs pywac speed and peak RAM.")
    p_bench.add_argument("file", help="Path to the Python source file.")
    p_bench.add_argument("func", nargs="?", default=None, help="Function name (optional if file has only one).")
    p_bench.add_argument(
        "--args",
        nargs="*",
        default=[],
        help="Arguments as Python literals (e.g. --args 32 or --args '[1, 2, 3]' 10).",
    )
    p_bench.add_argument(
        "-r", "--repeats", type=int, default=3, help="Number of timed repetitions (default: 3)."
    )
    p_bench.add_argument("--no-opt", action="store_true", help="Disable AST optimization passes.")
    p_bench.add_argument("--cache", action="store_true", help="Use persistent disk cache.")
    p_bench.add_argument("--cache-dir", default=None, help="Custom cache directory.")
    p_bench.set_defaults(handler=_cmd_bench)

    # pywac clear-cache
    p_clear = sub.add_parser("clear-cache", help="Delete cached .wasm artifacts from disk.")
    p_clear.add_argument("--cache-dir", default=None, help="Custom cache directory.")
    p_clear.set_defaults(handler=_cmd_clear_cache)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except Exception as exc:
        print(f"pywac error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())