"""Static type checker for the compiled subset of Python."""

import ast
from dataclasses import dataclass, field
from typing import NoReturn

from pywac.frontend.parser import SourceInfo

SCALAR_TYPES = {"int", "float", "bool"}
LIST_TYPES = {"list[int]": "int", "list[float]": "float"}


def is_half_const(node: ast.AST) -> bool:
    """Returns True if node is the exact float literal 0.5 (eligible for f64.sqrt)."""
    return isinstance(node, ast.Constant) and type(node.value) is float and node.value == 0.5


class PywacTypeError(TypeError):
    """Raised when a function violates pywac's static typing rules."""

    def __init__(
        self,
        message: str,
        *,
        filename: str | None = None,
        lineno: int | None = None,
        col_offset: int | None = None,
    ) -> None:
        super().__init__(message)
        self.filename = filename
        self.lineno = lineno
        self.col_offset = col_offset


@dataclass
class CheckedFunction:
    """Validated function metadata and expression type map for the backend."""

    name: str
    params: list[tuple[str, str]]
    return_type: str
    locals: dict[str, str]
    body: list[ast.stmt]
    node_types: dict[ast.AST, str] = field(default_factory=dict)
    uses_memory: bool = False
    source_info: SourceInfo | None = None
    helpers: list["CheckedFunction"] = field(default_factory=list)
    helper_names: list[str] = field(default_factory=list)


class TypeChecker:
    """Validates an AST FunctionDef and maps all locals and expressions to static types."""

    def __init__(
        self,
        func_def: ast.FunctionDef,
        source_info: SourceInfo | None = None,
        func_sigs: dict[str, tuple[list[tuple[str, str]], str]] | None = None,
    ) -> None:
        self.func_def = func_def
        self.source_info = source_info or getattr(func_def, "_pywac_source", None)
        self.func_sigs = func_sigs or {}
        self.name = func_def.name
        self.params: list[tuple[str, str]] = []
        self.locals: dict[str, str] = {}
        self.node_types: dict[ast.AST, str] = {}
        self.return_type: str = ""
        self.loop_depth: int = 0
        self.uses_memory: bool = False
        self._signature_checked: bool = False

    def _error(self, message: str, node: ast.AST | None = None) -> NoReturn:
        target = node if node is not None else self.func_def
        ast_lineno = getattr(target, "lineno", None)
        col_offset = getattr(target, "col_offset", None)

        filename: str | None = None
        real_lineno: int | None = ast_lineno
        detail = message

        if self.source_info is not None and ast_lineno is not None:
            filename = self.source_info.filename
            real_lineno = self.source_info.first_lineno + ast_lineno - 1
            location = f'  File "{filename}", line {real_lineno}, in {self.name}'

            if 1 <= ast_lineno <= len(self.source_info.lines):
                code_line = self.source_info.lines[ast_lineno - 1]
                if col_offset is not None and col_offset >= 0:
                    caret_pad = " " * min(col_offset, len(code_line))
                    detail = f"{message}\n{location}\n    {code_line}\n    {caret_pad}^"
                else:
                    detail = f"{message}\n{location}\n    {code_line}"
            else:
                detail = f"{message}\n{location}"
        elif ast_lineno is not None:
            detail = f"{message} (line {ast_lineno})"

        raise PywacTypeError(
            detail,
            filename=filename,
            lineno=real_lineno,
            col_offset=col_offset,
        )

    def check_signature(self) -> tuple[list[tuple[str, str]], str]:
        """Pass 1: validates parameter and return type annotations."""
        if self._signature_checked:
            return self.params, self.return_type

        for arg in self.func_def.args.args:
            arg_type = self._parse_annotation(
                arg.annotation, f"parameter '{arg.arg}'", fallback_node=arg
            )
            self.params.append((arg.arg, arg_type))
            self.locals[arg.arg] = arg_type

        self.return_type = self._parse_annotation(
            self.func_def.returns,
            f"return type of '{self.name}'",
            fallback_node=self.func_def,
        )
        self._signature_checked = True
        return self.params, self.return_type

    def check_body(
        self, func_sigs: dict[str, tuple[list[tuple[str, str]], str]] | None = None
    ) -> CheckedFunction:
        """Pass 2: validates all statements and expressions using known module signatures."""
        if not self._signature_checked:
            self.check_signature()

        if func_sigs is not None:
            self.func_sigs = func_sigs
        elif self.name not in self.func_sigs:
            self.func_sigs = {self.name: (self.params, self.return_type)}

        for stmt in self.func_def.body:
            self._check_stmt(stmt)

        return CheckedFunction(
            name=self.name,
            params=self.params,
            return_type=self.return_type,
            locals=self.locals,
            body=self.func_def.body,
            node_types=self.node_types,
            uses_memory=self.uses_memory,
            source_info=self.source_info,
        )

    def check(self) -> CheckedFunction:
        self.check_signature()
        return self.check_body()

    def _parse_annotation(
        self, node: ast.AST | None, label: str, fallback_node: ast.AST | None = None
    ) -> str:
        if isinstance(node, ast.Name) and node.id in SCALAR_TYPES:
            return node.id
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "list"
            and isinstance(node.slice, ast.Name)
            and node.slice.id in ("int", "float")
        ):
            self.uses_memory = True
            return f"list[{node.slice.id}]"
        self._error(
            f"Missing or unsupported type annotation for {label}. "
            "Supported types: int, float, bool, list[int], list[float].",
            node or fallback_node,
        )

    def _check_truthy(self, expr: ast.expr, context: str) -> None:
        cond_type = self._check_expr(expr)
        if cond_type in LIST_TYPES:
            self.uses_memory = True
        elif cond_type not in SCALAR_TYPES:
            self._error(
                f"{context} must be bool, int, float, or list, got '{cond_type}'.",
                expr,
            )

    # --- Statements ---
    def _check_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name):
                self._error("Only simple variable names can be annotated.", stmt.target)
            if stmt.value is None:
                self._error(f"Variable '{stmt.target.id}' must be initialized.", stmt)
            declared = self._parse_annotation(
                stmt.annotation, f"variable '{stmt.target.id}'", fallback_node=stmt
            )
            actual = self._check_expr(stmt.value)
            if actual != declared:
                self._error(
                    f"Cannot assign '{actual}' to '{stmt.target.id}: {declared}'.",
                    stmt.value,
                )
            self._register_local(stmt.target.id, declared, stmt.target)

        elif isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                self._error("Only single target assignments are supported.", stmt)
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                val_type = self._check_expr(stmt.value)
                self._register_local(target.id, val_type, target)
            elif isinstance(target, ast.Subscript):
                elem_type = self._check_subscript(target)
                val_type = self._check_expr(stmt.value)
                if val_type != elem_type:
                    self._error(
                        f"Cannot store '{val_type}' into array of '{elem_type}'.",
                        stmt.value,
                    )
            else:
                self._error(
                    "Only variable and array index assignments are supported.", target
                )

        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                var_name = stmt.target.id
                if var_name not in self.locals:
                    self._error(
                        f"Variable '{var_name}' used before assignment.", stmt.target
                    )
                left_type = self.locals[var_name]
            elif isinstance(stmt.target, ast.Subscript):
                left_type = self._check_subscript(stmt.target)
            else:
                self._error("Unsupported target for augmented assignment.", stmt.target)

            right_type = self._check_expr(stmt.value)
            result_type = self._check_binop_types(
                stmt.op, left_type, right_type, stmt, right_node=stmt.value
            )
            if result_type != left_type:
                self._error(
                    f"Augmented assignment cannot change type from '{left_type}' to '{result_type}'.",
                    stmt,
                )
            self.node_types[stmt] = result_type

        elif isinstance(stmt, ast.Return):
            if stmt.value is None:
                self._error(
                    f"Function '{self.name}' must return a '{self.return_type}'.", stmt
                )
            ret_type = self._check_expr(stmt.value)
            if ret_type != self.return_type:
                self._error(
                    f"Expected return type '{self.return_type}', got '{ret_type}'.",
                    stmt.value,
                )

        elif isinstance(stmt, ast.If):
            self._check_truthy(stmt.test, "'if' condition")
            for s in stmt.body:
                self._check_stmt(s)
            for s in stmt.orelse:
                self._check_stmt(s)

        elif isinstance(stmt, ast.While):
            self._check_truthy(stmt.test, "'while' condition")
            self.loop_depth += 1
            for s in stmt.body:
                self._check_stmt(s)
            self.loop_depth -= 1

        elif isinstance(stmt, ast.For):
            if not isinstance(stmt.target, ast.Name):
                self._error("'for' loop target must be a single variable name.", stmt.target)
            if not (
                isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
            ):
                self._error("'for' loops currently only support range(...).", stmt.iter)
            if not (1 <= len(stmt.iter.args) <= 3):
                self._error("range() takes 1 to 3 integer arguments.", stmt.iter)
            for arg in stmt.iter.args:
                arg_type = self._check_expr(arg)
                if arg_type != "int":
                    self._error(
                        f"range() arguments must be 'int', got '{arg_type}'.", arg
                    )

            self._register_local(stmt.target.id, "int", stmt.target)
            self.loop_depth += 1
            for s in stmt.body:
                self._check_stmt(s)
            self.loop_depth -= 1

        elif isinstance(stmt, (ast.Break, ast.Continue)):
            if self.loop_depth == 0:
                self._error(
                    f"'{type(stmt).__name__.lower()}' used outside a loop.", stmt
                )

        elif isinstance(stmt, ast.Pass):
            return

        else:
            self._error(f"Unsupported statement: {type(stmt).__name__}", stmt)

    def _register_local(self, name: str, var_type: str, node: ast.AST) -> None:
        if name in self.locals and self.locals[name] != var_type:
            self._error(
                f"Cannot change variable '{name}' from '{self.locals[name]}' to '{var_type}'.",
                node,
            )
        self.locals[name] = var_type

    def _check_subscript(self, node: ast.Subscript) -> str:
        arr_type = self._check_expr(node.value)
        if arr_type not in LIST_TYPES:
            self._error(
                f"Cannot index type '{arr_type}'; expected list[int] or list[float].",
                node.value,
            )
        idx_type = self._check_expr(node.slice)
        if idx_type != "int":
            self._error(f"Array index must be 'int', got '{idx_type}'.", node.slice)
        elem_type = LIST_TYPES[arr_type]
        self.node_types[node] = elem_type
        self.uses_memory = True
        return elem_type

    # --- Expressions ---
    def _check_expr(self, expr: ast.expr) -> str:
        if isinstance(expr, ast.Constant):
            # Check bool before int because bool is a subclass of int in Python
            if isinstance(expr.value, bool):
                expr_type = "bool"
            elif isinstance(expr.value, int):
                expr_type = "int"
            elif isinstance(expr.value, float):
                expr_type = "float"
            else:
                self._error(
                    f"Unsupported constant type: {type(expr.value).__name__}", expr
                )

        elif isinstance(expr, ast.Name):
            if expr.id not in self.locals:
                self._error(f"Undefined variable: '{expr.id}'", expr)
            expr_type = self.locals[expr.id]

        elif isinstance(expr, ast.List):
            if not expr.elts:
                self._error(
                    "Empty list [] is not supported; use [0] * n or [0.0] * n.", expr
                )
            first_type = self._check_expr(expr.elts[0])
            if first_type not in ("int", "float"):
                self._error(
                    f"Lists only support int or float elements, got '{first_type}'.",
                    expr.elts[0],
                )
            for elt in expr.elts[1:]:
                t = self._check_expr(elt)
                if t != first_type:
                    self._error(f"Mixed list types: '{first_type}' and '{t}'.", elt)
            self.uses_memory = True
            expr_type = f"list[{first_type}]"

        elif isinstance(expr, ast.Subscript):
            return self._check_subscript(expr)

        elif isinstance(expr, ast.IfExp):
            self._check_truthy(expr.test, "Ternary condition")
            body_type = self._check_expr(expr.body)
            orelse_type = self._check_expr(expr.orelse)
            if body_type != orelse_type:
                self._error(
                    f"Ternary branches must have matching types, got '{body_type}' and '{orelse_type}'.",
                    expr,
                )
            expr_type = body_type

        elif isinstance(expr, ast.UnaryOp):
            if isinstance(expr.op, (ast.USub, ast.UAdd)):
                operand_type = self._check_expr(expr.operand)
                if operand_type not in ("int", "float"):
                    self._error(
                        f"Unary +/- requires int or float, got '{operand_type}'.",
                        expr.operand,
                    )
                expr_type = operand_type
            elif isinstance(expr.op, ast.Not):
                self._check_truthy(expr.operand, "'not' operand")
                expr_type = "bool"
            else:
                self._error(
                    f"Unsupported unary operator: {type(expr.op).__name__}", expr
                )

        elif isinstance(expr, ast.BinOp):
            # Support compact array allocation: [0] * n or [0.0] * n
            if (
                isinstance(expr.op, ast.Mult)
                and isinstance(expr.left, ast.List)
                and len(expr.left.elts) == 1
            ):
                elem_type = self._check_expr(expr.left.elts[0])
                if elem_type not in ("int", "float"):
                    self._error(
                        f"Array element must be int or float, got '{elem_type}'.",
                        expr.left.elts[0],
                    )
                count_type = self._check_expr(expr.right)
                if count_type != "int":
                    self._error(
                        f"Array size must be 'int', got '{count_type}'.", expr.right
                    )
                self.uses_memory = True
                expr_type = f"list[{elem_type}]"
                self.node_types[expr.left] = expr_type
            else:
                left_type = self._check_expr(expr.left)
                right_type = self._check_expr(expr.right)
                expr_type = self._check_binop_types(
                    expr.op, left_type, right_type, expr, right_node=expr.right
                )

        elif isinstance(expr, ast.Compare):
            if len(expr.ops) != 1 or len(expr.comparators) != 1:
                self._error(
                    "Chained comparisons (like a < b < c) are not supported yet.", expr
                )
            left_type = self._check_expr(expr.left)
            right_type = self._check_expr(expr.comparators[0])
            if left_type in LIST_TYPES or right_type in LIST_TYPES:
                self._error("Direct list comparison is not supported yet.", expr)
            if left_type != right_type:
                if {left_type, right_type} != {"int", "float"}:
                    self._error(
                        f"Cannot compare '{left_type}' with '{right_type}'.", expr
                    )
            op = expr.ops[0]
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and left_type == "bool":
                self._error(
                    "Ordering comparisons (<, <=, >, >=) require int or float.", expr
                )
            expr_type = "bool"

        elif isinstance(expr, ast.BoolOp):
            for val in expr.values:
                val_type = self._check_expr(val)
                if val_type != "bool":
                    self._error(
                        f"Boolean operators require 'bool', got '{val_type}'.", val
                    )
            expr_type = "bool"

        elif isinstance(expr, ast.Call):
            if not isinstance(expr.func, ast.Name):
                self._error("Only direct function calls are supported.", expr.func)
            callee = expr.func.id

            if callee == "len":
                if len(expr.args) != 1:
                    self._error("len() expects exactly 1 argument.", expr)
                arg_type = self._check_expr(expr.args[0])
                if arg_type not in LIST_TYPES:
                    self._error(
                        f"len() requires list[int] or list[float], got '{arg_type}'.",
                        expr.args[0],
                    )
                self.uses_memory = True
                expr_type = "int"

            elif callee in ("int", "float"):
                if len(expr.args) != 1:
                    self._error(f"{callee}() expects exactly 1 argument.", expr)
                arg_type = self._check_expr(expr.args[0])
                if arg_type not in SCALAR_TYPES:
                    self._error(
                        f"Cannot convert '{arg_type}' using {callee}().", expr.args[0]
                    )
                expr_type = callee

            elif callee == "bool":
                if len(expr.args) != 1:
                    self._error("bool() expects exactly 1 argument.", expr)
                arg_type = self._check_expr(expr.args[0])
                if arg_type in LIST_TYPES:
                    self.uses_memory = True
                elif arg_type not in SCALAR_TYPES:
                    self._error(
                        f"Cannot convert '{arg_type}' using bool().", expr.args[0]
                    )
                expr_type = "bool"

            elif callee == "abs":
                if len(expr.args) != 1:
                    self._error("abs() expects exactly 1 argument.", expr)
                arg_type = self._check_expr(expr.args[0])
                if arg_type not in SCALAR_TYPES:
                    self._error(
                        f"abs() requires int, float, or bool, got '{arg_type}'.",
                        expr.args[0],
                    )
                expr_type = "float" if arg_type == "float" else "int"

            elif callee in ("min", "max"):
                if not expr.args:
                    self._error(f"{callee}() expects at least 1 argument.", expr)
                if len(expr.args) == 1:
                    arg_type = self._check_expr(expr.args[0])
                    if arg_type not in LIST_TYPES:
                        self._error(
                            f"Single-argument {callee}() requires list[int] or list[float], "
                            f"got '{arg_type}'.",
                            expr.args[0],
                        )
                    self.uses_memory = True
                    expr_type = LIST_TYPES[arg_type]
                else:
                    arg_types: list[str] = []
                    for arg_expr in expr.args:
                        t = self._check_expr(arg_expr)
                        if t not in ("int", "float"):
                            self._error(
                                f"{callee}() arguments must be int or float, got '{t}'.",
                                arg_expr,
                            )
                        arg_types.append(t)
                    expr_type = "float" if "float" in arg_types else "int"

            elif callee in self.func_sigs:
                callee_params, callee_ret = self.func_sigs[callee]
                if len(expr.args) != len(callee_params):
                    self._error(
                        f"'{callee}' expects {len(callee_params)} args, got {len(expr.args)}.",
                        expr,
                    )
                for arg_expr, (p_name, p_type) in zip(expr.args, callee_params):
                    arg_type = self._check_expr(arg_expr)
                    if arg_type != p_type and not (p_type == "float" and arg_type == "int"):
                        self._error(
                            f"Argument '{p_name}' expects '{p_type}', got '{arg_type}'.",
                            arg_expr,
                        )
                expr_type = callee_ret

            else:
                self._error(f"Unknown function call: '{callee}'", expr.func)

        else:
            self._error(f"Unsupported expression: {type(expr).__name__}", expr)

        self.node_types[expr] = expr_type
        return expr_type

    def _check_binop_types(
        self,
        op: ast.operator,
        left: str,
        right: str,
        node: ast.AST,
        right_node: ast.AST | None = None,
    ) -> str:
        if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
            if left not in ("int", "float") or right not in ("int", "float"):
                self._error(
                    f"Arithmetic requires int or float, got '{left}' and '{right}'.",
                    node,
                )
            return "float" if "float" in (left, right) else "int"
        if isinstance(op, ast.Div):
            if left not in ("int", "float") or right not in ("int", "float"):
                self._error(
                    f"'/' requires int or float, got '{left}' and '{right}'.", node
                )
            return "float"
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            if left != "int" or right != "int":
                self._error(
                    f"'//' and '%' require int operands, got '{left}' and '{right}'.",
                    node,
                )
            return "int"
        if isinstance(op, ast.Pow):
            if left == "int" and right == "int":
                return "int"
            if left == "float" and right == "int":
                return "float"
            if left in ("int", "float") and right_node is not None and is_half_const(right_node):
                return "float"
            self._error(
                f"Power '**' supports int ** int, float ** int, or x ** 0.5; "
                f"got '{left}' ** '{right}'.",
                node,
            )
        self._error(f"Unsupported binary operator: {type(op).__name__}", node)


def check_function(
    func_def: ast.FunctionDef, source_info: SourceInfo | None = None
) -> CheckedFunction:
    """Convenience entry point to type-check a single parsed function."""
    return TypeChecker(func_def, source_info=source_info).check()


def check_module(
    func_defs: list[ast.FunctionDef],
    source_infos: list[SourceInfo | None] | None = None,
) -> CheckedFunction:
    """Type-checks an entry function together with all its discovered helper functions."""
    if not func_defs:
        raise ValueError("Expected at least one function to type-check.")

    infos = source_infos if source_infos is not None else [None] * len(func_defs)
    checkers = [
        TypeChecker(fd, source_info=si) for fd, si in zip(func_defs, infos)
    ]

    # Pass 1: collect all function signatures (enables mutual recursion)
    func_sigs: dict[str, tuple[list[tuple[str, str]], str]] = {}
    for tc in checkers:
        func_sigs[tc.name] = tc.check_signature()

    # Pass 2: check all function bodies against the shared signature table
    checked_list = [tc.check_body(func_sigs) for tc in checkers]
    root = checked_list[0]
    root.helpers = checked_list[1:]
    root.helper_names = [h.name for h in root.helpers]

    if any(fn.uses_memory for fn in checked_list):
        root.uses_memory = True

    return root