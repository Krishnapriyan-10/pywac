"""Compile-time AST optimization passes for pywac."""

import ast
import math
from dataclasses import dataclass

from pywac.frontend.typechecker import CheckedFunction

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


@dataclass
class OptimizationStats:
    """Tracks how many optimizations were applied during compilation."""

    constants_folded: int = 0
    identities_simplified: int = 0
    dead_branches_removed: int = 0
    unreachable_stmts_removed: int = 0

    @property
    def total(self) -> int:
        return (
            self.constants_folded
            + self.identities_simplified
            + self.dead_branches_removed
            + self.unreachable_stmts_removed
        )

    def merge(self, other: "OptimizationStats") -> None:
        self.constants_folded += other.constants_folded
        self.identities_simplified += other.identities_simplified
        self.dead_branches_removed += other.dead_branches_removed
        self.unreachable_stmts_removed += other.unreachable_stmts_removed


def _is_int(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_float(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is float


def _is_bool(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is bool


def _is_const_scalar(node: ast.AST) -> bool:
    return _is_bool(node) or _is_int(node) or _is_float(node)


class ASTOptimizer(ast.NodeTransformer):
    """Performs constant folding, identity simplification, and dead-code removal."""

    def __init__(self, node_types: dict[ast.AST, str] | None = None) -> None:
        self.node_types = node_types or {}
        self.stats = OptimizationStats()

    def _type_of(self, node: ast.AST) -> str | None:
        if node in self.node_types:
            return self.node_types[node]
        if _is_bool(node):
            return "bool"
        if _is_int(node):
            return "int"
        if _is_float(node):
            return "float"
        return None

    def optimize(self, func_def: ast.FunctionDef) -> tuple[ast.FunctionDef, OptimizationStats]:
        func_def.body = self._optimize_block(func_def.body)
        ast.fix_missing_locations(func_def)
        return func_def, self.stats

    def _optimize_block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for idx, stmt in enumerate(stmts):
            transformed = self.visit(stmt)
            if transformed is None:
                continue
            if isinstance(transformed, list):
                result.extend(transformed)
            else:
                result.append(transformed)

            # Drop unreachable code immediately after return, break, or continue
            if result and isinstance(result[-1], (ast.Return, ast.Break, ast.Continue)):
                skipped = len(stmts) - idx - 1
                if skipped > 0:
                    self.stats.unreachable_stmts_removed += skipped
                break
        return result

    # --- Statement Optimizations ---
    def visit_If(self, node: ast.If):
        node.test = self.visit(node.test)
        if _is_const_scalar(node.test):
            self.stats.dead_branches_removed += 1
            chosen = node.body if bool(node.test.value) else node.orelse
            return self._optimize_block(chosen)
        node.body = self._optimize_block(node.body)
        node.orelse = self._optimize_block(node.orelse)
        return node

    def visit_While(self, node: ast.While):
        node.test = self.visit(node.test)
        if _is_const_scalar(node.test) and not bool(node.test.value):
            self.stats.dead_branches_removed += 1
            return None
        node.body = self._optimize_block(node.body)
        return node

    def visit_For(self, node: ast.For):
        node.iter = self.visit(node.iter)
        node.body = self._optimize_block(node.body)
        return node

    def visit_AugAssign(self, node: ast.AugAssign):
        node.target = self.visit(node.target)
        node.value = self.visit(node.value)
        # Only drop no-op augmented assignments on simple int variables
        if (
            isinstance(node.target, ast.Name)
            and self._type_of(node) == "int"
            and _is_int(node.value)
        ):
            if isinstance(node.op, (ast.Add, ast.Sub)) and node.value.value == 0:
                self.stats.identities_simplified += 1
                return None
            if isinstance(node.op, (ast.Mult, ast.FloorDiv, ast.Pow)) and node.value.value == 1:
                self.stats.identities_simplified += 1
                return None
        return node

    # --- Expression Optimizations ---
    def visit_IfExp(self, node: ast.IfExp):
        node.test = self.visit(node.test)
        if _is_const_scalar(node.test):
            self.stats.dead_branches_removed += 1
            chosen = node.body if bool(node.test.value) else node.orelse
            return self.visit(chosen)
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp):
        node = self.generic_visit(node)
        operand = node.operand

        if isinstance(node.op, ast.UAdd) and (_is_int(operand) or _is_float(operand)):
            self.stats.constants_folded += 1
            return operand

        if isinstance(node.op, ast.USub):
            if _is_int(operand):
                res = -operand.value
                if I64_MIN <= res <= I64_MAX:
                    self.stats.constants_folded += 1
                    return ast.Constant(value=res)
            elif _is_float(operand):
                self.stats.constants_folded += 1
                return ast.Constant(value=-operand.value)

        if isinstance(node.op, ast.Not) and _is_const_scalar(operand):
            self.stats.constants_folded += 1
            return ast.Constant(value=not bool(operand.value))

        return node

    def visit_BinOp(self, node: ast.BinOp):
        node = self.generic_visit(node)
        left, right, op = node.left, node.right, node.op

        # 1. Constant folding for pure integer operations
        if _is_int(left) and _is_int(right) and not isinstance(op, ast.Div):
            lval, rval = left.value, right.value
            res: int | None = None
            if isinstance(op, ast.Add):
                res = lval + rval
            elif isinstance(op, ast.Sub):
                res = lval - rval
            elif isinstance(op, ast.Mult):
                res = lval * rval
            elif isinstance(op, ast.FloorDiv) and rval != 0:
                res = lval // rval
            elif isinstance(op, ast.Mod) and rval != 0:
                res = lval % rval
            elif isinstance(op, ast.Pow) and rval >= 0:
                if lval in (-1, 0, 1) or rval <= 63:
                    res = lval ** rval

            if res is not None and I64_MIN <= res <= I64_MAX:
                self.stats.constants_folded += 1
                return ast.Constant(value=res)

        # 2. Constant folding for floats, mixed int/float, int / int, and power
        is_num_pair = (_is_int(left) or _is_float(left)) and (_is_int(right) or _is_float(right))
        if is_num_pair and (_is_float(left) or _is_float(right) or isinstance(op, ast.Div)):
            lval, rval = float(left.value), float(right.value)
            fres: float | None = None
            if isinstance(op, ast.Add):
                fres = lval + rval
            elif isinstance(op, ast.Sub):
                fres = lval - rval
            elif isinstance(op, ast.Mult):
                fres = lval * rval
            elif isinstance(op, ast.Div) and rval != 0.0:
                fres = lval / rval
            elif isinstance(op, ast.Pow):
                if _is_float(left) and _is_int(right):
                    exp_i = right.value
                    if not (lval == 0.0 and exp_i < 0) and abs(exp_i) <= 1024:
                        try:
                            fres = lval ** exp_i
                        except (OverflowError, ZeroDivisionError):
                            fres = None
                elif _is_float(right) and right.value == 0.5 and lval >= 0.0:
                    fres = math.sqrt(lval + 0.0)

            if fres is not None and math.isfinite(fres):
                self.stats.constants_folded += 1
                return ast.Constant(value=fres)

        # 3. Algebraic identities (strictly for integer expressions)
        if self._type_of(node) == "int":
            if isinstance(op, ast.Add):
                if _is_int(right) and right.value == 0:
                    self.stats.identities_simplified += 1
                    return left
                if _is_int(left) and left.value == 0:
                    self.stats.identities_simplified += 1
                    return right

            elif isinstance(op, ast.Sub):
                if _is_int(right) and right.value == 0:
                    self.stats.identities_simplified += 1
                    return left

            elif isinstance(op, ast.Mult):
                if _is_int(right) and right.value == 1:
                    self.stats.identities_simplified += 1
                    return left
                if _is_int(left) and left.value == 1:
                    self.stats.identities_simplified += 1
                    return right
                if isinstance(left, ast.Name) and _is_int(right) and right.value == 0:
                    self.stats.identities_simplified += 1
                    return ast.Constant(value=0)
                if isinstance(right, ast.Name) and _is_int(left) and left.value == 0:
                    self.stats.identities_simplified += 1
                    return ast.Constant(value=0)

            elif isinstance(op, ast.FloorDiv):
                if _is_int(right) and right.value == 1:
                    self.stats.identities_simplified += 1
                    return left

            elif isinstance(op, ast.Pow):
                if _is_int(right) and right.value == 1:
                    self.stats.identities_simplified += 1
                    return left
                if isinstance(left, ast.Name) and _is_int(right) and right.value == 0:
                    self.stats.identities_simplified += 1
                    return ast.Constant(value=1)

        return node

    def visit_Call(self, node: ast.Call):
        node = self.generic_visit(node)
        if not isinstance(node.func, ast.Name):
            return node

        callee = node.func.id
        if callee == "abs" and len(node.args) == 1:
            arg = node.args[0]
            if _is_bool(arg):
                self.stats.constants_folded += 1
                return ast.Constant(value=1 if arg.value else 0)
            if _is_int(arg):
                res = abs(arg.value)
                if I64_MIN <= res <= I64_MAX:
                    self.stats.constants_folded += 1
                    return ast.Constant(value=res)
            if _is_float(arg):
                self.stats.constants_folded += 1
                return ast.Constant(value=abs(arg.value))

        elif callee in ("min", "max") and len(node.args) >= 2:
            if all(_is_int(a) or _is_float(a) for a in node.args):
                is_float = any(_is_float(a) for a in node.args)
                vals = [float(a.value) if is_float else a.value for a in node.args]
                best = vals[0]
                for v in vals[1:]:
                    if (callee == "min" and v < best) or (callee == "max" and v > best):
                        best = v
                self.stats.constants_folded += 1
                return ast.Constant(value=best)

        return node

    def visit_Compare(self, node: ast.Compare):
        node = self.generic_visit(node)
        if len(node.ops) == 1 and len(node.comparators) == 1:
            left, right = node.left, node.comparators[0]
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                ops_map = {
                    ast.Eq: lambda a, b: a == b,
                    ast.NotEq: lambda a, b: a != b,
                    ast.Lt: lambda a, b: a < b,
                    ast.LtE: lambda a, b: a <= b,
                    ast.Gt: lambda a, b: a > b,
                    ast.GtE: lambda a, b: a >= b,
                }
                op = node.ops[0]
                if type(op) in ops_map:
                    if type(left.value) is type(right.value):
                        self.stats.constants_folded += 1
                        return ast.Constant(value=ops_map[type(op)](left.value, right.value))
                    if (_is_int(left) or _is_float(left)) and (_is_int(right) or _is_float(right)):
                        self.stats.constants_folded += 1
                        return ast.Constant(
                            value=ops_map[type(op)](float(left.value), float(right.value))
                        )
        return node

    def visit_BoolOp(self, node: ast.BoolOp):
        values = [self.visit(v) for v in node.values]
        is_and = isinstance(node.op, ast.And)
        new_vals: list[ast.expr] = []

        for v in values:
            if _is_bool(v):
                if is_and and v.value is True:
                    self.stats.constants_folded += 1
                    continue
                if is_and and v.value is False:
                    self.stats.constants_folded += 1
                    if not new_vals:
                        return ast.Constant(value=False)
                    new_vals.append(v)
                    break
                if (not is_and) and v.value is False:
                    self.stats.constants_folded += 1
                    continue
                if (not is_and) and v.value is True:
                    self.stats.constants_folded += 1
                    if not new_vals:
                        return ast.Constant(value=True)
                    new_vals.append(v)
                    break
            new_vals.append(v)

        if not new_vals:
            return ast.Constant(value=True if is_and else False)
        if len(new_vals) == 1:
            return new_vals[0]
        node.values = new_vals
        return node


def optimize_ast(
    func_def: ast.FunctionDef, node_types: dict[ast.AST, str] | None = None
) -> tuple[ast.FunctionDef, OptimizationStats]:
    """Runs all AST optimization passes on a single function."""
    return ASTOptimizer(node_types).optimize(func_def)


def optimize_module(
    func_defs: list[ast.FunctionDef], checked_root: CheckedFunction
) -> tuple[list[ast.FunctionDef], OptimizationStats]:
    """Optimizes the entry function and all helper functions, returning combined stats."""
    all_checked = [checked_root, *checked_root.helpers]
    total_stats = OptimizationStats()
    optimized_defs: list[ast.FunctionDef] = []

    for fd, chk in zip(func_defs, all_checked):
        opt_fd, stats = optimize_ast(fd, chk.node_types)
        optimized_defs.append(opt_fd)
        total_stats.merge(stats)

    return optimized_defs, total_stats