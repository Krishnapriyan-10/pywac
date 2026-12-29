"""Persistent disk cache for compiled pywac WebAssembly modules."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from pywac.backend.opcodes import WASM_HEADER
from pywac.frontend.parser import SourceInfo
from pywac.frontend.typechecker import CheckedFunction
from pywac.middleend.optimizer import OptimizationStats

# Bump whenever the emitted WASM binary layout or metadata schema changes
CACHE_FORMAT_VERSION = "pywac-cache-v3"


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Returns the directory where pywac stores cached .wasm artifacts."""
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("PYWAC_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "pywac_cache"


def make_cache_key(source: str, *, optimize: bool, extra: str = "") -> str:
    """Computes a deterministic SHA-256 cache key for a function's source and settings."""
    hasher = hashlib.sha256()
    hasher.update(CACHE_FORMAT_VERSION.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(b"opt=1" if optimize else b"opt=0")
    hasher.update(b"\x00")
    hasher.update(source.encode("utf-8"))
    if extra:
        hasher.update(b"\x00")
        hasher.update(extra.encode("utf-8"))
    return hasher.hexdigest()


def _safe_stem(func_name: str, key: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", func_name).strip("_") or "fn"
    return f"{clean}_{key[:16]}"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_cached(
    key: str,
    func_name: str,
    source_info: SourceInfo | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[bytes, CheckedFunction, OptimizationStats | None] | None:
    """Loads cached (wasm_bytes, checked, opt_stats) if present and valid."""
    directory = get_cache_dir(cache_dir)
    stem = _safe_stem(func_name, key)
    wasm_path = directory / f"{stem}.wasm"
    meta_path = directory / f"{stem}.json"

    if not (wasm_path.is_file() and meta_path.is_file()):
        return None

    try:
        wasm_bytes = wasm_path.read_bytes()
        if not wasm_bytes.startswith(WASM_HEADER):
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != CACHE_FORMAT_VERSION or meta.get("key") != key:
            return None

        checked = CheckedFunction(
            name=str(meta["name"]),
            params=[(str(p_name), str(p_type)) for p_name, p_type in meta["params"]],
            return_type=str(meta["return_type"]),
            locals={str(k): str(v) for k, v in meta["locals"].items()},
            body=[],
            uses_memory=bool(meta["uses_memory"]),
            source_info=source_info,
            helper_names=[str(h) for h in meta.get("helper_names", [])],
        )

        opt_data = meta.get("opt_stats")
        if opt_data is not None:
            opt_stats: OptimizationStats | None = OptimizationStats(
                constants_folded=int(opt_data["constants_folded"]),
                identities_simplified=int(opt_data["identities_simplified"]),
                dead_branches_removed=int(opt_data["dead_branches_removed"]),
                unreachable_stmts_removed=int(opt_data["unreachable_stmts_removed"]),
            )
        else:
            opt_stats = None

        return wasm_bytes, checked, opt_stats
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def save_cached(
    key: str,
    wasm_bytes: bytes,
    checked: CheckedFunction,
    opt_stats: OptimizationStats | None,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Saves compiled .wasm bytes and metadata to disk; returns the .wasm path."""
    directory = get_cache_dir(cache_dir)
    stem = _safe_stem(checked.name, key)
    wasm_path = directory / f"{stem}.wasm"
    meta_path = directory / f"{stem}.json"

    meta = {
        "format_version": CACHE_FORMAT_VERSION,
        "key": key,
        "name": checked.name,
        "params": [[p_name, p_type] for p_name, p_type in checked.params],
        "return_type": checked.return_type,
        "locals": dict(checked.locals),
        "uses_memory": checked.uses_memory,
        "helper_names": list(checked.helper_names),
        "opt_stats": (
            {
                "constants_folded": opt_stats.constants_folded,
                "identities_simplified": opt_stats.identities_simplified,
                "dead_branches_removed": opt_stats.dead_branches_removed,
                "unreachable_stmts_removed": opt_stats.unreachable_stmts_removed,
            }
            if opt_stats is not None
            else None
        ),
    }

    try:
        directory.mkdir(parents=True, exist_ok=True)
        # Write .wasm first so readers only see a complete pair once .json exists
        _atomic_write_bytes(wasm_path, wasm_bytes)
        _atomic_write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        return wasm_path
    except OSError:
        return None


def clear_cache(cache_dir: str | Path | None = None) -> int:
    """Deletes cached pywac .wasm and .json files and returns how many were removed."""
    directory = get_cache_dir(cache_dir)
    if not directory.is_dir():
        return 0

    removed = 0
    for pattern in ("*.wasm", "*.json"):
        for path in directory.glob(pattern):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed