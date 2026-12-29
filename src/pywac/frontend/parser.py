"""Parses Python functions and discovers called helper functions for compilation."""

import ast
from collections import deque
from dataclasses import dataclass
import inspect
import textwrap
from typing import Callable, Iterable

BUILTIN_CALLS = {"range", "len", "int", "float", "bool", "abs", "min", "max"}


@dataclass
class SourceInfo:
    """Stores source file location and dedented lines for clear compiler diagnostics."""

    filename: str
    first_lineno: int
    lines: list[str]
    source: str


def _strip_docstring(func_def: ast.FunctionDef) -> None:
    if (
        func_def.body
        and isinstance(func_def.body[0], ast.Expr)
        and isinstance(func_def.body[0].value, ast.Constant)
        and isinstance(func_def.body[0].value.value, str)
    ):
        func_def.body = func_def.body[1:]


def _unwrap_callable(obj: object) -> Callable | None:
    """Unwraps a pywac-compiled wrapper back to its original Python function."""
    py_fn = getattr(obj, "py_func", None)
    if callable(py_fn) and inspect.isfunction(py_fn):
        return py_fn
    if inspect.isfunction(obj):
        return obj
    return None


def _find_called_names(func_def: ast.FunctionDef) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(func_def):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in BUILTIN_CALLS and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def parse_function_with_source(
    source_or_func: Callable | str,
) -> tuple[ast.FunctionDef, SourceInfo]:
    """Parses a function or source string and returns (FunctionDef, SourceInfo)."""
    if callable(source_or_func):
        target = _unwrap_callable(source_or_func) or source_or_func
        raw_lines, first_lineno = inspect.getsourcelines(target)
        filename = inspect.getsourcefile(target) or "<unknown>"
        source = textwrap.dedent("".join(raw_lines))
    elif isinstance(source_or_func, str):
        filename = "<string>"
        first_lineno = 1
        source = textwrap.dedent(source_or_func)
    else:
        raise TypeError("Expected a Python function or source code string.")

    tree = ast.parse(source, filename=filename)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("pywac expects a single function definition here.")

    func_def = tree.body[0]
    _strip_docstring(func_def)

    source_info = SourceInfo(
        filename=filename,
        first_lineno=first_lineno,
        lines=source.splitlines(),
        source=source,
    )
    func_def._pywac_source = source_info  # type: ignore[attr-defined]
    return func_def, source_info


def discover_module_functions(
    source_or_func: Callable | str,
    *,
    helpers: Iterable[Callable] | None = None,
) -> tuple[list[ast.FunctionDef], list[SourceInfo]]:
    """Parses the entry function and recursively discovers all called helper functions."""
    if isinstance(source_or_func, str):
        source = textwrap.dedent(source_or_func)
        tree = ast.parse(source, filename="<string>")
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not defs or len(defs) != len(tree.body):
            raise ValueError("Source string must contain only function definitions.")
        src_info = SourceInfo(
            filename="<string>",
            first_lineno=1,
            lines=source.splitlines(),
            source=source,
        )
        for fd in defs:
            _strip_docstring(fd)
            fd._pywac_source = src_info  # type: ignore[attr-defined]
        # Treat the last definition as entry if multiple defs exist (helpers defined first)
        if len(defs) > 1:
            defs = [defs[-1], *defs[:-1]]
        return defs, [src_info for _ in defs]

    if not callable(source_or_func):
        raise TypeError("Expected a Python function or source code string.")

    root_fn = _unwrap_callable(source_or_func) or source_or_func
    explicit_helpers: dict[str, Callable] = {}
    if helpers is not None:
        for h in helpers:
            unwrapped = _unwrap_callable(h)
            if unwrapped is None:
                raise TypeError(f"Helper '{h!r}' must be a Python or pywac-compiled function.")
            explicit_helpers[unwrapped.__name__] = unwrapped

    func_defs: list[ast.FunctionDef] = []
    source_infos: list[SourceInfo] = []
    visited: set[str] = set()

    root_def, root_src = parse_function_with_source(root_fn)
    func_defs.append(root_def)
    source_infos.append(root_src)
    visited.add(root_def.name)

    queue: deque[tuple[Callable, ast.FunctionDef]] = deque([(root_fn, root_def)])

    while queue:
        cur_fn, cur_def = queue.popleft()
        try:
            nonlocals = inspect.getclosurevars(cur_fn).nonlocals
        except (TypeError, ValueError):
            nonlocals = {}
        globals_map = getattr(cur_fn, "__globals__", {})

        for callee in _find_called_names(cur_def):
            if callee in visited:
                continue

            candidate_obj = None
            if callee in explicit_helpers:
                candidate_obj = explicit_helpers[callee]
            elif callee in nonlocals:
                candidate_obj = nonlocals[callee]
            elif callee in globals_map:
                candidate_obj = globals_map[callee]

            helper_fn = _unwrap_callable(candidate_obj)
            if helper_fn is None:
                # Leave unresolved so TypeChecker reports a precise line-numbered error
                continue

            helper_def, helper_src = parse_function_with_source(helper_fn)
            if helper_def.name != callee:
                helper_def.name = callee
            func_defs.append(helper_def)
            source_infos.append(helper_src)
            visited.add(callee)
            queue.append((helper_fn, helper_def))

    return func_defs, source_infos


def parse_function(source_or_func: Callable | str) -> ast.FunctionDef:
    """Returns the AST FunctionDef node for a Python function or source string."""
    func_def, _ = parse_function_with_source(source_or_func)
    return func_def