"""pywac: A pure-Python compiler targeting WebAssembly."""

from pathlib import Path
from typing import Callable, Iterable

from pywac.backend.emitter import emit_wasm
from pywac.backend.runtime import load_wasm_function
from pywac.cache import clear_cache, load_cached, make_cache_key, save_cached
from pywac.frontend.parser import discover_module_functions
from pywac.frontend.typechecker import CheckedFunction, PywacTypeError, check_module
from pywac.middleend.optimizer import OptimizationStats, optimize_module

__all__ = ["compile", "compile_to_wasm", "explain", "clear_cache", "PywacTypeError"]


def _compile_pipeline(
    func: Callable | str,
    *,
    optimize: bool = True,
    cache: bool = False,
    cache_dir: str | Path | None = None,
    helpers: Iterable[Callable] | None = None,
) -> tuple[bytes, CheckedFunction, OptimizationStats | None, bool]:
    """Runs the multi-function compile pipeline with optional persistent disk caching."""
    func_defs, source_infos = discover_module_functions(func, helpers=helpers)
    root_name = func_defs[0].name
    combined_source = "\n# --- pywac-unit ---\n".join(si.source for si in source_infos)
    cache_key: str | None = None

    if cache:
        cache_key = make_cache_key(combined_source, optimize=optimize)
        cached = load_cached(cache_key, root_name, source_infos[0], cache_dir=cache_dir)
        if cached is not None:
            wasm_bytes, checked, opt_stats = cached
            return wasm_bytes, checked, opt_stats, True

    checked = check_module(func_defs, source_infos)
    opt_stats: OptimizationStats | None = None
    if optimize:
        func_defs, opt_stats = optimize_module(func_defs, checked)
        checked = check_module(func_defs, source_infos)

    wasm_bytes = emit_wasm(checked)

    if cache:
        key = cache_key or make_cache_key(combined_source, optimize=optimize)
        save_cached(key, wasm_bytes, checked, opt_stats, cache_dir=cache_dir)

    return wasm_bytes, checked, opt_stats, False


def compile_to_wasm(
    func: Callable | str,
    *,
    optimize: bool = True,
    cache: bool = False,
    cache_dir: str | Path | None = None,
    helpers: Iterable[Callable] | None = None,
) -> bytes:
    """Compiles a Python function (and called helpers) and returns raw .wasm bytes."""
    wasm_bytes, _, _, _ = _compile_pipeline(
        func, optimize=optimize, cache=cache, cache_dir=cache_dir, helpers=helpers
    )
    return wasm_bytes


def compile(
    func: Callable | None = None,
    *,
    optimize: bool = True,
    cache: bool = False,
    cache_dir: str | Path | None = None,
    helpers: Iterable[Callable] | None = None,
) -> Callable:
    """Decorator that compiles a statically typed Python function to WebAssembly."""
    helper_list = list(helpers) if helpers is not None else None

    def decorator(fn: Callable) -> Callable:
        raw_fn = getattr(fn, "py_func", None) or fn
        wasm_bytes, checked, opt_stats, cache_hit = _compile_pipeline(
            raw_fn,
            optimize=optimize,
            cache=cache,
            cache_dir=cache_dir,
            helpers=helper_list,
        )
        wrapper = load_wasm_function(
            wasm_bytes, checked, py_func=raw_fn, opt_stats=opt_stats
        )
        wrapper.optimized = optimize
        wrapper.cache_enabled = cache
        wrapper.cache_hit = cache_hit
        wrapper._helpers = helper_list
        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


def explain(func: Callable, *, optimize: bool = True) -> str:
    """Returns a human-readable compilation and optimization report for a function."""
    if hasattr(func, "wasm_bytes") and hasattr(func, "_checked"):
        compiled = func
        used_opt = getattr(compiled, "optimized", compiled.opt_stats is not None)
    else:
        compiled = compile(func, optimize=optimize)
        used_opt = optimize

    checked = compiled._checked
    wasm_size = len(compiled.wasm_bytes)
    sig_params = ", ".join(f"{name}: {typ}" for name, typ in checked.params)
    signature = f"{checked.name}({sig_params}) -> {checked.return_type}"

    size_line = f"{wasm_size} bytes"
    if used_opt and compiled.py_func is not None:
        raw_size = len(
            compile_to_wasm(
                compiled.py_func,
                optimize=False,
                helpers=getattr(compiled, "_helpers", None),
            )
        )
        if raw_size > 0 and raw_size != wasm_size:
            saved_pct = (1.0 - wasm_size / raw_size) * 100.0
            size_line = (
                f"{wasm_size} bytes (unoptimized: {raw_size} bytes, {saved_pct:.1f}% smaller)"
            )

    if checked.uses_memory:
        mem_line = "Linear RAM Arena (64 KiB initial page, dynamically growable)"
    else:
        mem_line = "Register-only (0 bytes linear RAM)"

    param_names = {name for name, _ in checked.params}
    local_vars = [
        f"{name}: {typ}" for name, typ in checked.locals.items() if name not in param_names
    ]
    locals_line = ", ".join(local_vars) if local_vars else "none"

    helper_names = getattr(checked, "helper_names", [])
    helpers_line = ", ".join(helper_names) if helper_names else "none"

    if getattr(compiled, "cache_enabled", False):
        cache_line = (
            "Hit (loaded from disk)"
            if getattr(compiled, "cache_hit", False)
            else "Miss (compiled & saved)"
        )
    else:
        cache_line = "Disabled"

    lines = [
        f"=== pywac report: {checked.name} ===",
        f"Signature    : {signature}",
    ]

    if checked.source_info is not None:
        lines.append(
            f"Source       : {checked.source_info.filename}:{checked.source_info.first_lineno}"
        )

    lines.extend([
        f"Helpers      : {helpers_line}",
        f"WASM Binary  : {size_line}",
        f"Memory Model : {mem_line}",
        f"Disk Cache   : {cache_line}",
        f"Locals       : {locals_line}",
    ])

    stats = compiled.opt_stats
    if used_opt and stats is not None:
        lines.extend([
            f"Optimizer    : Enabled ({stats.total} total passes applied)",
            f"  - Constants folded        : {stats.constants_folded}",
            f"  - Identities simplified   : {stats.identities_simplified}",
            f"  - Dead branches removed   : {stats.dead_branches_removed}",
            f"  - Unreachable stmts cut   : {stats.unreachable_stmts_removed}",
        ])
    else:
        lines.append("Optimizer    : Disabled")

    if checked.uses_memory and compiled.last_memory_bytes > 0:
        lines.append(
            f"Last Run RAM : {compiled.last_heap_bytes} bytes used / "
            f"{compiled.last_memory_bytes} bytes allocated"
        )

    return "\n".join(lines)