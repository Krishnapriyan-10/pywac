"""Executes compiled WebAssembly modules inside Wasmtime."""

import array
import struct
import sys
from typing import Callable, NoReturn
from wasmtime import Instance, Module, Store, Trap, WasmtimeError

from pywac.backend import opcodes as op
from pywac.frontend.typechecker import CheckedFunction
from pywac.middleend.optimizer import OptimizationStats

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

_INT_BUFFER_FMTS = {"b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"}
_FLOAT_BUFFER_FMTS = _INT_BUFFER_FMTS | {"e", "f", "d"}


def _raise_python_exception(err_code: int, exc: Exception, fn_name: str) -> NoReturn:
    """Translates a pywac error code or native Wasmtime trap into a Python exception."""
    if err_code == op.ERR_INT_ZERO_DIV:
        raise ZeroDivisionError("integer division or modulo by zero") from None
    if err_code == op.ERR_FLOAT_ZERO_DIV:
        raise ZeroDivisionError("float division by zero") from None
    if err_code == op.ERR_INDEX:
        raise IndexError("list index out of range") from None
    if err_code == op.ERR_RANGE_STEP:
        raise ValueError("range() arg 3 must not be zero") from None
    if err_code == op.ERR_MEMORY:
        raise MemoryError("WebAssembly linear memory allocation failed") from None
    if err_code == op.ERR_MISSING_RETURN:
        raise RuntimeError(
            f"{fn_name}() reached end of function without returning a value"
        ) from None
    if err_code == op.ERR_EMPTY_SEQ:
        raise ValueError("min()/max() iterable argument is empty") from None
    if err_code == op.ERR_NEG_EXP:
        raise ValueError(
            "negative exponent is not supported for int ** int; use float(base) ** exp"
        ) from None
    if err_code == op.ERR_DOMAIN:
        raise ValueError("math domain error: cannot take square root of negative number") from None

    # Fallback mapping for native WebAssembly traps (e.g., stack overflow, int(nan))
    msg = str(exc).lower()
    if "call stack exhausted" in msg or "stack overflow" in msg:
        raise RecursionError("maximum recursion depth exceeded") from None
    if "integer divide by zero" in msg:
        raise ZeroDivisionError("integer division or modulo by zero") from None
    if "invalid conversion to integer" in msg:
        raise ValueError("cannot convert float NaN to integer") from None
    if "integer overflow" in msg:
        raise OverflowError("value overflows 64-bit signed integer") from None
    if "out of bounds memory access" in msg:
        raise IndexError("list index out of range") from None

    raise exc


def _pack_array(val, p_type: str, fn_name: str, param_name: str) -> bytes:
    """Validates and packs a Python list or 1D buffer into WASM linear memory bytes."""
    is_int = p_type == "list[int]"
    typecode = "q" if is_int else "d"

    # 1. Fast buffer path (array.array, memoryview, NumPy arrays)
    if not isinstance(val, (list, tuple, bytes, bytearray)):
        try:
            mv = memoryview(val)
        except TypeError:
            mv = None

        if mv is not None:
            try:
                if mv.ndim != 1:
                    raise TypeError(
                        f"{fn_name}() argument '{param_name}' expects a 1D buffer, got {mv.ndim}D"
                    )
                fmt = mv.format.lstrip("@=<>!")
                is_little_endian = sys.byteorder == "little" and not mv.format.startswith((">", "!"))

                # Zero-unpack fast path for contiguous 64-bit signed int / float64 buffers
                if is_little_endian and mv.c_contiguous and mv.itemsize == 8:
                    if (is_int and fmt in ("q", "l")) or (not is_int and fmt == "d"):
                        return struct.pack("<q", len(mv)) + mv.tobytes()

                allowed_fmts = _INT_BUFFER_FMTS if is_int else _FLOAT_BUFFER_FMTS
                if fmt not in allowed_fmts:
                    raise TypeError(
                        f"{fn_name}() argument '{param_name}' expects {p_type}, "
                        f"got buffer with incompatible format '{mv.format}'"
                    )

                try:
                    raw = array.array(typecode, mv).tobytes()
                except OverflowError as exc:
                    raise OverflowError(
                        f"{fn_name}() argument '{param_name}' contains a value outside 64-bit range"
                    ) from exc
                except TypeError as exc:
                    raise TypeError(
                        f"{fn_name}() argument '{param_name}' expects {p_type}"
                    ) from exc
                return struct.pack("<q", len(mv)) + raw
            finally:
                mv.release()

    # 2. Standard Python list / tuple path (validated at C speed by array.array)
    if not isinstance(val, (list, tuple)):
        raise TypeError(
            f"{fn_name}() argument '{param_name}' expects {p_type} or 1D buffer, "
            f"got {type(val).__name__}"
        )

    try:
        raw = array.array(typecode, val).tobytes()
    except OverflowError as exc:
        raise OverflowError(
            f"{fn_name}() argument '{param_name}' contains a value outside 64-bit range"
        ) from exc
    except TypeError as exc:
        raise TypeError(
            f"{fn_name}() argument '{param_name}' expects elements compatible with {p_type}"
        ) from exc

    return struct.pack("<q", len(val)) + raw


def load_wasm_function(
    wasm_bytes: bytes,
    checked: CheckedFunction,
    py_func: Callable | None = None,
    opt_stats: OptimizationStats | None = None,
) -> Callable:
    """Instantiates a .wasm binary and returns a ready-to-call Python wrapper."""
    store = Store()
    module = Module(store.engine, wasm_bytes)
    instance = Instance(store, module, [])
    exports = instance.exports(store)
    wasm_fn = exports[checked.name]
    memory = exports["memory"] if checked.uses_memory else None
    err_global = exports.get("__pywac_err")

    params = checked.params
    return_type = checked.return_type
    fn_name = checked.name

    def wrapper(*args):
        if len(args) != len(params):
            raise TypeError(
                f"{fn_name}() takes {len(params)} arguments, got {len(args)}"
            )

        converted = []
        heap_ptr = 8  # Bytes 0..7 store the arena heap pointer
        packed_inputs: list[tuple[int, bytes]] = []

        for val, (p_name, p_type) in zip(args, params):
            if p_type == "bool":
                if not isinstance(val, bool):
                    raise TypeError(
                        f"{fn_name}() argument '{p_name}' expects bool, got {type(val).__name__}"
                    )
                converted.append(1 if val else 0)

            elif p_type == "int":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise TypeError(
                        f"{fn_name}() argument '{p_name}' expects int, got {type(val).__name__}"
                    )
                if val < I64_MIN or val > I64_MAX:
                    raise OverflowError(
                        f"{fn_name}() argument '{p_name}' value {val} overflows 64-bit signed int"
                    )
                converted.append(val)

            elif p_type == "float":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError(
                        f"{fn_name}() argument '{p_name}' expects float, got {type(val).__name__}"
                    )
                try:
                    converted.append(float(val))
                except OverflowError as exc:
                    raise OverflowError(
                        f"{fn_name}() argument '{p_name}' value {val} overflows 64-bit float"
                    ) from exc

            elif p_type in ("list[int]", "list[float]"):
                buf = _pack_array(val, p_type, fn_name, p_name)
                packed_inputs.append((heap_ptr, buf))
                converted.append(heap_ptr)
                heap_ptr += len(buf)

        if memory is not None:
            cur_len = memory.data_len(store)
            if heap_ptr > cur_len:
                delta = ((heap_ptr - cur_len) + 65535) // 65536
                memory.grow(store, delta)
            for offset, buf in packed_inputs:
                memory.write(store, buf, start=offset)
            # Initialize arena heap_ptr at memory byte 0
            memory.write(store, struct.pack("<I", heap_ptr), start=0)

        if err_global is not None:
            err_global.set_value(store, op.ERR_NONE)

        try:
            result = wasm_fn(store, *converted)
        except (Trap, WasmtimeError) as exc:
            err_code = int(err_global.value(store)) if err_global is not None else 0
            _raise_python_exception(err_code, exc, fn_name)

        if memory is not None:
            wrapper.last_memory_bytes = memory.data_len(store)
            wrapper.last_heap_bytes = struct.unpack("<I", memory.read(store, 0, 4))[0]

        if return_type == "bool":
            return bool(result)
        if return_type in ("list[int]", "list[float]"):
            assert memory is not None
            length = struct.unpack("<q", memory.read(store, result, result + 8))[0]
            raw = memory.read(store, result + 8, result + 8 + length * 8)
            typecode = "q" if return_type == "list[int]" else "d"
            out = array.array(typecode)
            out.frombytes(raw)
            return out.tolist()
        return result

    wrapper.__name__ = fn_name
    wrapper.wasm_bytes = wasm_bytes
    wrapper.py_func = py_func
    wrapper.opt_stats = opt_stats
    wrapper._checked = checked
    wrapper.last_memory_bytes = 0
    wrapper.last_heap_bytes = 0
    return wrapper