"""Translates type-checked Python functions into raw WebAssembly (.wasm) bytes."""

import ast

from pywac.backend import opcodes as op
from pywac.backend.encoding import (
    encode_f64,
    encode_section,
    encode_sleb128,
    encode_string,
    encode_uleb128,
    encode_vec,
)
from pywac.frontend.typechecker import CheckedFunction, LIST_TYPES, is_half_const

TYPE_MAP = {
    "int": op.TYPE_I64,
    "float": op.TYPE_F64,
    "bool": op.TYPE_I32,
    "list[int]": op.TYPE_I32,
    "list[float]": op.TYPE_I32,
}

# Cap single array allocations (~2 GiB) to prevent 32-bit pointer wraparound
MAX_ARRAY_LEN = (1 << 28) - 1


class _FunctionBodyEmitter:
    """Emits the instruction stream and local declarations for a single function."""

    def __init__(
        self,
        checked: CheckedFunction,
        func_indices: dict[str, int],
        func_sigs: dict[str, tuple[list[tuple[str, str]], str]],
    ) -> None:
        self.fn = checked
        self.func_indices = func_indices
        self.func_sigs = func_sigs
        self.code = bytearray()
        self.local_indices: dict[str, int] = {}
        self.extra_local_types: list[int] = []
        self.control_depth: int = 0
        # Stack of (break_level, continue_level) for nested loops
        self.loop_stack: list[tuple[int, int]] = []

        # Assign indices: parameters first, then user local variables
        for idx, (param_name, _) in enumerate(self.fn.params):
            self.local_indices[param_name] = idx

        for var_name, var_type in self.fn.locals.items():
            if var_name not in self.local_indices:
                self.local_indices[var_name] = len(self.fn.params) + len(self.extra_local_types)
                self.extra_local_types.append(TYPE_MAP[var_type])

    def _alloc_temp(self, wasm_type: int) -> int:
        """Allocates an internal hidden local variable."""
        idx = len(self.fn.params) + len(self.extra_local_types)
        self.extra_local_types.append(wasm_type)
        return idx

    def _emit_trap(self, err_code: int) -> None:
        """Records a pywac error code in global 0 ('__pywac_err') and triggers a WASM trap."""
        self._emit_i32_const(err_code)
        self.code.append(op.OP_GLOBAL_SET)
        self.code.extend(encode_uleb128(0))
        self.code.append(op.OP_UNREACHABLE)

    def emit_body(self) -> bytes:
        for stmt in self.fn.body:
            self._emit_stmt(stmt)

        # Trap cleanly if control falls off the end without returning a value
        self._emit_trap(op.ERR_MISSING_RETURN)

        local_decls = [encode_uleb128(1) + bytes([t]) for t in self.extra_local_types]
        return encode_vec(local_decls) + bytes(self.code) + bytes([op.OP_END])

    # --- Statements ---
    def _emit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.AnnAssign):
            assert isinstance(stmt.target, ast.Name) and stmt.value is not None
            self._emit_expr(stmt.value)
            self._emit_local_set(self.local_indices[stmt.target.id])

        elif isinstance(stmt, ast.Assign):
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                self._emit_expr(stmt.value)
                self._emit_local_set(self.local_indices[target.id])
            elif isinstance(target, ast.Subscript):
                elem_type = self.fn.node_types[target]
                self._emit_checked_elem_addr(target.value, target.slice)
                self._emit_expr(stmt.value)
                store_op = op.OP_I64_STORE if elem_type == "int" else op.OP_F64_STORE
                self._emit_mem_op(store_op, align=3, offset=8)

        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                idx = self.local_indices[stmt.target.id]
                var_type = self.fn.locals[stmt.target.id]
                self._emit_local_get(idx)
                self._emit_aug_rhs_and_op(stmt.op, var_type, stmt.value)
                self._emit_local_set(idx)
            elif isinstance(stmt.target, ast.Subscript):
                elem_type = self.fn.node_types[stmt.target]
                addr_tmp = self._alloc_temp(op.TYPE_I32)
                self._emit_checked_elem_addr(stmt.target.value, stmt.target.slice)
                self._emit_local_set(addr_tmp)

                load_op = op.OP_I64_LOAD if elem_type == "int" else op.OP_F64_LOAD
                store_op = op.OP_I64_STORE if elem_type == "int" else op.OP_F64_STORE

                self._emit_local_get(addr_tmp)
                self._emit_local_get(addr_tmp)
                self._emit_mem_op(load_op, align=3, offset=8)
                self._emit_aug_rhs_and_op(stmt.op, elem_type, stmt.value)
                self._emit_mem_op(store_op, align=3, offset=8)

        elif isinstance(stmt, ast.Return):
            assert stmt.value is not None
            self._emit_expr(stmt.value)
            self.code.append(op.OP_RETURN)

        elif isinstance(stmt, ast.If):
            self._emit_truthy(stmt.test)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self.control_depth += 1
            for s in stmt.body:
                self._emit_stmt(s)
            if stmt.orelse:
                self.code.append(op.OP_ELSE)
                for s in stmt.orelse:
                    self._emit_stmt(s)
            self.code.append(op.OP_END)
            self.control_depth -= 1

        elif isinstance(stmt, ast.While):
            self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
            self.control_depth += 1
            break_level = self.control_depth

            self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
            self.control_depth += 1
            continue_level = self.control_depth

            self._emit_truthy(stmt.test)
            self.code.append(op.OP_I32_EQZ)
            self._emit_br_if(self.control_depth - break_level)

            self.loop_stack.append((break_level, continue_level))
            for s in stmt.body:
                self._emit_stmt(s)
            self.loop_stack.pop()

            self._emit_br(self.control_depth - continue_level)

            self.code.append(op.OP_END)  # end loop
            self.control_depth -= 1
            self.code.append(op.OP_END)  # end block
            self.control_depth -= 1

        elif isinstance(stmt, ast.For):
            self._emit_for_range(stmt)

        elif isinstance(stmt, ast.Break):
            break_level, _ = self.loop_stack[-1]
            self._emit_br(self.control_depth - break_level)

        elif isinstance(stmt, ast.Continue):
            _, continue_level = self.loop_stack[-1]
            self._emit_br(self.control_depth - continue_level)

        elif isinstance(stmt, ast.Pass):
            self.code.append(op.OP_NOP)

    def _emit_aug_rhs_and_op(
        self, bin_op: ast.operator, target_type: str, rhs_expr: ast.expr
    ) -> None:
        """Emits rhs and operation for augmented assignment when lhs is already on stack."""
        if isinstance(bin_op, ast.Pow):
            if target_type == "int":
                self._emit_expr(rhs_expr)
                self._emit_int_pow()
            elif is_half_const(rhs_expr):
                self._emit_float_sqrt()
            else:
                self._emit_expr(rhs_expr)
                self._emit_float_int_pow()
            return

        self._emit_expr_as(rhs_expr, target_type)
        self._emit_binop_opcode(bin_op, target_type)

    def _emit_for_range(self, stmt: ast.For) -> None:
        assert isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Call)
        args = stmt.iter.args
        loop_var = self.local_indices[stmt.target.id]
        stop_var = self._alloc_temp(op.TYPE_I64)
        step_var = self._alloc_temp(op.TYPE_I64)

        if len(args) == 1:
            self._emit_i64_const(0)
            self._emit_local_set(loop_var)
            self._emit_expr(args[0])
            self._emit_local_set(stop_var)
            self._emit_i64_const(1)
            self._emit_local_set(step_var)
        elif len(args) == 2:
            self._emit_expr(args[0])
            self._emit_local_set(loop_var)
            self._emit_expr(args[1])
            self._emit_local_set(stop_var)
            self._emit_i64_const(1)
            self._emit_local_set(step_var)
        else:
            self._emit_expr(args[0])
            self._emit_local_set(loop_var)
            self._emit_expr(args[1])
            self._emit_local_set(stop_var)
            self._emit_expr(args[2])
            self._emit_local_set(step_var)

        # Match Python: range(..., 0) raises ValueError
        self._emit_local_get(step_var)
        self.code.append(op.OP_I64_EQZ)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_RANGE_STEP)
        self.code.append(op.OP_END)

        self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
        self.control_depth += 1
        break_level = self.control_depth

        self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
        self.control_depth += 1
        head_level = self.control_depth

        self._emit_local_get(step_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_GT_S)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self.control_depth += 1
        self._emit_local_get(loop_var)
        self._emit_local_get(stop_var)
        self.code.append(op.OP_I64_GE_S)
        self._emit_br_if(self.control_depth - break_level)
        self.code.append(op.OP_ELSE)
        self._emit_local_get(loop_var)
        self._emit_local_get(stop_var)
        self.code.append(op.OP_I64_LE_S)
        self._emit_br_if(self.control_depth - break_level)
        self.code.append(op.OP_END)
        self.control_depth -= 1

        self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
        self.control_depth += 1
        continue_level = self.control_depth

        self.loop_stack.append((break_level, continue_level))
        for s in stmt.body:
            self._emit_stmt(s)
        self.loop_stack.pop()

        self.code.append(op.OP_END)  # end continue block
        self.control_depth -= 1

        self._emit_local_get(loop_var)
        self._emit_local_get(step_var)
        self.code.append(op.OP_I64_ADD)
        self._emit_local_set(loop_var)

        self._emit_br(self.control_depth - head_level)

        self.code.append(op.OP_END)  # end loop
        self.control_depth -= 1
        self.code.append(op.OP_END)  # end break block
        self.control_depth -= 1

    # --- Expressions ---
    def _emit_expr_as(self, expr: ast.expr, target_type: str) -> None:
        """Emits an expression and promotes int -> float when needed."""
        self._emit_expr(expr)
        actual_type = self.fn.node_types[expr]
        if target_type == "float" and actual_type == "int":
            self.code.append(op.OP_F64_CONVERT_I64_S)

    def _emit_truthy(self, expr: ast.expr) -> None:
        """Emits an expression converted to a WebAssembly i32 truth value (0 or 1)."""
        expr_type = self.fn.node_types[expr]
        self._emit_expr(expr)
        if expr_type == "int":
            self._emit_i64_const(0)
            self.code.append(op.OP_I64_NE)
        elif expr_type == "float":
            self.code.append(op.OP_F64_CONST)
            self.code.extend(encode_f64(0.0))
            self.code.append(op.OP_F64_NE)
        elif expr_type in LIST_TYPES:
            self._emit_mem_op(op.OP_I64_LOAD, align=3, offset=0)
            self._emit_i64_const(0)
            self.code.append(op.OP_I64_NE)

    def _emit_expr(self, expr: ast.expr) -> None:
        expr_type = self.fn.node_types[expr]

        if isinstance(expr, ast.Constant):
            if expr_type == "bool":
                self._emit_i32_const(1 if expr.value else 0)
            elif expr_type == "int":
                assert isinstance(expr.value, int)
                self._emit_i64_const(expr.value)
            elif expr_type == "float":
                assert isinstance(expr.value, float)
                self.code.append(op.OP_F64_CONST)
                self.code.extend(encode_f64(expr.value))

        elif isinstance(expr, ast.Name):
            self._emit_local_get(self.local_indices[expr.id])

        elif isinstance(expr, ast.List):
            self._emit_list_literal(expr, LIST_TYPES[expr_type])

        elif isinstance(expr, ast.Subscript):
            self._emit_checked_elem_addr(expr.value, expr.slice)
            load_op = op.OP_I64_LOAD if expr_type == "int" else op.OP_F64_LOAD
            self._emit_mem_op(load_op, align=3, offset=8)

        elif isinstance(expr, ast.IfExp):
            self._emit_truthy(expr.test)
            self.code.extend([op.OP_IF, TYPE_MAP[expr_type]])
            self.control_depth += 1
            self._emit_expr(expr.body)
            self.code.append(op.OP_ELSE)
            self._emit_expr(expr.orelse)
            self.code.append(op.OP_END)
            self.control_depth -= 1

        elif isinstance(expr, ast.UnaryOp):
            if isinstance(expr.op, ast.UAdd):
                self._emit_expr(expr.operand)
            elif isinstance(expr.op, ast.USub):
                if expr_type == "int":
                    self._emit_i64_const(0)
                    self._emit_expr(expr.operand)
                    self.code.append(op.OP_I64_SUB)
                else:
                    self._emit_expr(expr.operand)
                    self.code.append(op.OP_F64_NEG)
            elif isinstance(expr.op, ast.Not):
                self._emit_truthy(expr.operand)
                self.code.append(op.OP_I32_EQZ)

        elif isinstance(expr, ast.BinOp):
            if (
                isinstance(expr.op, ast.Mult)
                and isinstance(expr.left, ast.List)
                and len(expr.left.elts) == 1
            ):
                self._emit_array_repeat(expr.left.elts[0], expr.right, LIST_TYPES[expr_type])
            elif isinstance(expr.op, ast.Pow):
                left_type = self.fn.node_types[expr.left]
                right_type = self.fn.node_types[expr.right]
                if left_type == "int" and right_type == "int":
                    self._emit_expr(expr.left)
                    self._emit_expr(expr.right)
                    self._emit_int_pow()
                elif is_half_const(expr.right):
                    self._emit_expr_as(expr.left, "float")
                    self._emit_float_sqrt()
                else:
                    self._emit_expr_as(expr.left, "float")
                    self._emit_expr(expr.right)
                    self._emit_float_int_pow()
            else:
                self._emit_expr_as(expr.left, expr_type)
                self._emit_expr_as(expr.right, expr_type)
                self._emit_binop_opcode(expr.op, expr_type)

        elif isinstance(expr, ast.Compare):
            left_type = self.fn.node_types[expr.left]
            right_type = self.fn.node_types[expr.comparators[0]]
            cmp_type = "float" if "float" in (left_type, right_type) else left_type
            self._emit_expr_as(expr.left, cmp_type)
            self._emit_expr_as(expr.comparators[0], cmp_type)
            self._emit_compare_opcode(expr.ops[0], cmp_type)

        elif isinstance(expr, ast.BoolOp):
            self._emit_boolop(expr.op, expr.values)

        elif isinstance(expr, ast.Call):
            assert isinstance(expr.func, ast.Name)
            callee = expr.func.id
            if callee == "len":
                self._emit_expr(expr.args[0])
                self._emit_mem_op(op.OP_I64_LOAD, align=3, offset=0)
            elif callee == "int":
                arg_type = self.fn.node_types[expr.args[0]]
                self._emit_expr(expr.args[0])
                if arg_type == "float":
                    self.code.append(op.OP_I64_TRUNC_F64_S)
                elif arg_type == "bool":
                    self.code.append(op.OP_I64_EXTEND_I32_U)
            elif callee == "float":
                arg_type = self.fn.node_types[expr.args[0]]
                self._emit_expr(expr.args[0])
                if arg_type == "int":
                    self.code.append(op.OP_F64_CONVERT_I64_S)
                elif arg_type == "bool":
                    self.code.append(op.OP_F64_CONVERT_I32_U)
            elif callee == "bool":
                self._emit_truthy(expr.args[0])
            elif callee == "abs":
                self._emit_abs(expr.args[0])
            elif callee in ("min", "max"):
                self._emit_minmax(callee, expr.args, expr_type)
            elif callee in self.func_indices:
                callee_params, _ = self.func_sigs[callee]
                for arg, (_, p_type) in zip(expr.args, callee_params):
                    self._emit_expr_as(arg, p_type)
                self.code.append(op.OP_CALL)
                self.code.extend(encode_uleb128(self.func_indices[callee]))

    # --- Built-in & Power Helpers ---
    def _emit_abs(self, arg_expr: ast.expr) -> None:
        arg_type = self.fn.node_types[arg_expr]
        if arg_type == "float":
            self._emit_expr(arg_expr)
            self.code.append(op.OP_F64_ABS)
        elif arg_type == "bool":
            self._emit_expr(arg_expr)
            self.code.append(op.OP_I64_EXTEND_I32_U)
        else:
            val_var = self._alloc_temp(op.TYPE_I64)
            self._emit_expr(arg_expr)
            self._emit_local_tee(val_var)
            self._emit_i64_const(0)
            self.code.append(op.OP_I64_LT_S)
            self.code.extend([op.OP_IF, op.TYPE_I64])
            self._emit_i64_const(0)
            self._emit_local_get(val_var)
            self.code.append(op.OP_I64_SUB)
            self.code.append(op.OP_ELSE)
            self._emit_local_get(val_var)
            self.code.append(op.OP_END)

    def _emit_minmax(self, callee: str, args: list[ast.expr], res_type: str) -> None:
        cmp_op = (
            (op.OP_I64_LT_S if callee == "min" else op.OP_I64_GT_S)
            if res_type == "int"
            else (op.OP_F64_LT if callee == "min" else op.OP_F64_GT)
        )

        if len(args) == 1:
            ptr_var = self._alloc_temp(op.TYPE_I32)
            n_var = self._alloc_temp(op.TYPE_I64)
            idx_var = self._alloc_temp(op.TYPE_I64)
            best_var = self._alloc_temp(TYPE_MAP[res_type])
            cur_var = self._alloc_temp(TYPE_MAP[res_type])
            load_op = op.OP_I64_LOAD if res_type == "int" else op.OP_F64_LOAD

            self._emit_expr(args[0])
            self._emit_local_tee(ptr_var)
            self._emit_mem_op(op.OP_I64_LOAD, align=3, offset=0)
            self._emit_local_tee(n_var)
            self.code.append(op.OP_I64_EQZ)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self._emit_trap(op.ERR_EMPTY_SEQ)
            self.code.append(op.OP_END)

            # best = arr[0]
            self._emit_local_get(ptr_var)
            self._emit_mem_op(load_op, align=3, offset=8)
            self._emit_local_set(best_var)

            # Loop i = 1 .. n - 1
            self._emit_i64_const(1)
            self._emit_local_set(idx_var)
            self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
            self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
            self._emit_local_get(idx_var)
            self._emit_local_get(n_var)
            self.code.append(op.OP_I64_GE_S)
            self._emit_br_if(1)

            self._emit_local_get(ptr_var)
            self._emit_local_get(idx_var)
            self.code.append(op.OP_I32_WRAP_I64)
            self._emit_i32_const(3)
            self.code.append(op.OP_I32_SHL)
            self.code.append(op.OP_I32_ADD)
            self._emit_mem_op(load_op, align=3, offset=8)
            self._emit_local_tee(cur_var)
            self._emit_local_get(best_var)
            self.code.append(cmp_op)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self._emit_local_get(cur_var)
            self._emit_local_set(best_var)
            self.code.append(op.OP_END)

            self._emit_local_get(idx_var)
            self._emit_i64_const(1)
            self.code.append(op.OP_I64_ADD)
            self._emit_local_set(idx_var)
            self._emit_br(0)
            self.code.append(op.OP_END)
            self.code.append(op.OP_END)

            self._emit_local_get(best_var)
            return

        # 2+ scalar arguments (preserves exact Python tie-breaking & NaN rules)
        best_var = self._alloc_temp(TYPE_MAP[res_type])
        cur_var = self._alloc_temp(TYPE_MAP[res_type])

        self._emit_expr_as(args[0], res_type)
        self._emit_local_set(best_var)

        for arg in args[1:]:
            self._emit_expr_as(arg, res_type)
            self._emit_local_tee(cur_var)
            self._emit_local_get(best_var)
            self.code.append(cmp_op)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self._emit_local_get(cur_var)
            self._emit_local_set(best_var)
            self.code.append(op.OP_END)

        self._emit_local_get(best_var)

    def _emit_int_pow(self) -> None:
        """Computes i64 base ** exp via binary exponentiation (traps if exp < 0)."""
        base_var = self._alloc_temp(op.TYPE_I64)
        exp_var = self._alloc_temp(op.TYPE_I64)
        res_var = self._alloc_temp(op.TYPE_I64)

        self._emit_local_set(exp_var)
        self._emit_local_set(base_var)

        self._emit_local_get(exp_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_NEG_EXP)
        self.code.append(op.OP_END)

        self._emit_i64_const(1)
        self._emit_local_set(res_var)

        self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
        self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
        self._emit_local_get(exp_var)
        self.code.append(op.OP_I64_EQZ)
        self._emit_br_if(1)

        self._emit_local_get(exp_var)
        self._emit_i64_const(1)
        self.code.append(op.OP_I64_AND)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_NE)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(res_var)
        self._emit_local_get(base_var)
        self.code.append(op.OP_I64_MUL)
        self._emit_local_set(res_var)
        self.code.append(op.OP_END)

        self._emit_local_get(exp_var)
        self._emit_i64_const(1)
        self.code.append(op.OP_I64_SHR_U)
        self._emit_local_tee(exp_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_NE)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(base_var)
        self._emit_local_get(base_var)
        self.code.append(op.OP_I64_MUL)
        self._emit_local_set(base_var)
        self.code.append(op.OP_END)

        self._emit_br(0)
        self.code.append(op.OP_END)
        self.code.append(op.OP_END)

        self._emit_local_get(res_var)

    def _emit_float_int_pow(self) -> None:
        """Computes f64 base ** i64 exp (supports negative exponents & traps on 0.0**-k)."""
        base_var = self._alloc_temp(op.TYPE_F64)
        exp_var = self._alloc_temp(op.TYPE_I64)
        res_var = self._alloc_temp(op.TYPE_F64)

        self._emit_local_set(exp_var)
        self._emit_local_set(base_var)

        self._emit_local_get(exp_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(base_var)
        self.code.append(op.OP_F64_CONST)
        self.code.extend(encode_f64(0.0))
        self.code.append(op.OP_F64_EQ)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_FLOAT_ZERO_DIV)
        self.code.append(op.OP_END)
        self.code.append(op.OP_F64_CONST)
        self.code.extend(encode_f64(1.0))
        self._emit_local_get(base_var)
        self.code.append(op.OP_F64_DIV)
        self._emit_local_set(base_var)
        self._emit_i64_const(0)
        self._emit_local_get(exp_var)
        self.code.append(op.OP_I64_SUB)
        self._emit_local_set(exp_var)
        self.code.append(op.OP_END)

        self.code.append(op.OP_F64_CONST)
        self.code.extend(encode_f64(1.0))
        self._emit_local_set(res_var)

        self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
        self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
        self._emit_local_get(exp_var)
        self.code.append(op.OP_I64_EQZ)
        self._emit_br_if(1)

        self._emit_local_get(exp_var)
        self._emit_i64_const(1)
        self.code.append(op.OP_I64_AND)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_NE)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(res_var)
        self._emit_local_get(base_var)
        self.code.append(op.OP_F64_MUL)
        self._emit_local_set(res_var)
        self.code.append(op.OP_END)

        self._emit_local_get(exp_var)
        self._emit_i64_const(1)
        self.code.append(op.OP_I64_SHR_U)
        self._emit_local_tee(exp_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_NE)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(base_var)
        self._emit_local_get(base_var)
        self.code.append(op.OP_F64_MUL)
        self._emit_local_set(base_var)
        self.code.append(op.OP_END)

        self._emit_br(0)
        self.code.append(op.OP_END)
        self.code.append(op.OP_END)

        self._emit_local_get(res_var)

    def _emit_float_sqrt(self) -> None:
        """Computes x ** 0.5 via native f64.sqrt (traps ValueError on x < 0.0)."""
        x_var = self._alloc_temp(op.TYPE_F64)
        self._emit_local_tee(x_var)
        self.code.append(op.OP_F64_CONST)
        self.code.extend(encode_f64(0.0))
        self.code.append(op.OP_F64_LT)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_DOMAIN)
        self.code.append(op.OP_END)

        # Normalize -0.0 -> +0.0 before sqrt to match Python (-0.0) ** 0.5 == +0.0
        self._emit_local_get(x_var)
        self.code.append(op.OP_F64_CONST)
        self.code.extend(encode_f64(0.0))
        self.code.append(op.OP_F64_ADD)
        self.code.append(op.OP_F64_SQRT)

    # --- Linear Memory Helpers ---
    def _emit_alloc_block(self, n_var: int, ptr_var: int) -> None:
        """Arena bump-allocator: allocates 8 + n*8 bytes in WASM linear RAM."""
        new_ptr_var = self._alloc_temp(op.TYPE_I32)
        cur_bytes_var = self._alloc_temp(op.TYPE_I32)

        # Trap with MemoryError if n < 0 or exceeds safe 32-bit address range
        self._emit_local_get(n_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self._emit_local_get(n_var)
        self._emit_i64_const(MAX_ARRAY_LEN)
        self.code.append(op.OP_I64_GT_S)
        self.code.append(op.OP_I32_OR)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_MEMORY)
        self.code.append(op.OP_END)

        # Load current heap_ptr from byte 0
        self._emit_i32_const(0)
        self._emit_mem_op(op.OP_I32_LOAD, align=2, offset=0)
        self._emit_local_set(ptr_var)

        # new_ptr = ptr + 8 + (n << 3)
        self._emit_local_get(ptr_var)
        self._emit_i32_const(8)
        self.code.append(op.OP_I32_ADD)
        self._emit_local_get(n_var)
        self.code.append(op.OP_I32_WRAP_I64)
        self._emit_i32_const(3)
        self.code.append(op.OP_I32_SHL)
        self.code.append(op.OP_I32_ADD)
        self._emit_local_set(new_ptr_var)

        # cur_bytes = memory.size * 65536
        self.code.extend([op.OP_MEMORY_SIZE, 0x00])
        self._emit_i32_const(16)
        self.code.append(op.OP_I32_SHL)
        self._emit_local_set(cur_bytes_var)

        # Dynamically grow WASM linear memory if needed
        self._emit_local_get(new_ptr_var)
        self._emit_local_get(cur_bytes_var)
        self.code.append(op.OP_I32_GT_U)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(new_ptr_var)
        self._emit_local_get(cur_bytes_var)
        self.code.append(op.OP_I32_SUB)
        self._emit_i32_const(65535)
        self.code.append(op.OP_I32_ADD)
        self._emit_i32_const(16)
        self.code.append(op.OP_I32_SHR_U)
        self.code.extend([op.OP_MEMORY_GROW, 0x00])
        self._emit_i32_const(-1)
        self.code.append(op.OP_I32_EQ)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_MEMORY)
        self.code.append(op.OP_END)
        self.code.append(op.OP_END)

        # Update heap_ptr at byte 0 and write array length header at ptr
        self._emit_i32_const(0)
        self._emit_local_get(new_ptr_var)
        self._emit_mem_op(op.OP_I32_STORE, align=2, offset=0)

        self._emit_local_get(ptr_var)
        self._emit_local_get(n_var)
        self._emit_mem_op(op.OP_I64_STORE, align=3, offset=0)

    def _emit_array_repeat(self, fill_expr: ast.expr, count_expr: ast.expr, elem_type: str) -> None:
        """Compiles [val] * n into a contiguous flat buffer in linear RAM."""
        n_var = self._alloc_temp(op.TYPE_I64)
        ptr_var = self._alloc_temp(op.TYPE_I32)
        fill_var = self._alloc_temp(TYPE_MAP[elem_type])
        idx_var = self._alloc_temp(op.TYPE_I64)

        self._emit_expr(fill_expr)
        self._emit_local_set(fill_var)
        self._emit_expr(count_expr)
        self._emit_local_set(n_var)

        # Match Python: [val] * n with n < 0 returns an empty list of length 0
        self._emit_local_get(n_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_i64_const(0)
        self._emit_local_set(n_var)
        self.code.append(op.OP_END)

        self._emit_alloc_block(n_var, ptr_var)

        # Fill every slot with fill_var (ensures clean values across arena resets)
        store_op = op.OP_I64_STORE if elem_type == "int" else op.OP_F64_STORE
        self._emit_i64_const(0)
        self._emit_local_set(idx_var)

        self.code.extend([op.OP_BLOCK, op.BLOCK_VOID])
        self.code.extend([op.OP_LOOP, op.BLOCK_VOID])
        self._emit_local_get(idx_var)
        self._emit_local_get(n_var)
        self.code.append(op.OP_I64_GE_S)
        self._emit_br_if(1)

        self._emit_local_get(ptr_var)
        self._emit_local_get(idx_var)
        self.code.append(op.OP_I32_WRAP_I64)
        self._emit_i32_const(3)
        self.code.append(op.OP_I32_SHL)
        self.code.append(op.OP_I32_ADD)
        self._emit_local_get(fill_var)
        self._emit_mem_op(store_op, align=3, offset=8)

        self._emit_local_get(idx_var)
        self._emit_i64_const(1)
        self.code.append(op.OP_I64_ADD)
        self._emit_local_set(idx_var)
        self._emit_br(0)
        self.code.append(op.OP_END)
        self.code.append(op.OP_END)

        self._emit_local_get(ptr_var)

    def _emit_list_literal(self, node: ast.List, elem_type: str) -> None:
        """Compiles a literal like [10, 20, 30] into linear RAM."""
        n_var = self._alloc_temp(op.TYPE_I64)
        ptr_var = self._alloc_temp(op.TYPE_I32)
        self._emit_i64_const(len(node.elts))
        self._emit_local_set(n_var)
        self._emit_alloc_block(n_var, ptr_var)

        store_op = op.OP_I64_STORE if elem_type == "int" else op.OP_F64_STORE
        for idx, elt in enumerate(node.elts):
            self._emit_local_get(ptr_var)
            self._emit_expr(elt)
            self._emit_mem_op(store_op, align=3, offset=8 + idx * 8)

        self._emit_local_get(ptr_var)

    def _emit_checked_elem_addr(self, arr_expr: ast.expr, idx_expr: ast.expr) -> None:
        """Pushes ptr + (idx << 3) after handling Python negative indices and bounds checks."""
        ptr_var = self._alloc_temp(op.TYPE_I32)
        idx_var = self._alloc_temp(op.TYPE_I64)
        len_var = self._alloc_temp(op.TYPE_I64)

        self._emit_expr(arr_expr)
        self._emit_local_set(ptr_var)
        self._emit_expr(idx_expr)
        self._emit_local_set(idx_var)

        # Load array length once
        self._emit_local_get(ptr_var)
        self._emit_mem_op(op.OP_I64_LOAD, align=3, offset=0)
        self._emit_local_set(len_var)

        # Python negative index support: if idx < 0, idx += len(arr)
        self._emit_local_get(idx_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_local_get(idx_var)
        self._emit_local_get(len_var)
        self.code.append(op.OP_I64_ADD)
        self._emit_local_set(idx_var)
        self.code.append(op.OP_END)

        # Bounds check: idx < 0 or idx >= len(arr) -> IndexError
        self._emit_local_get(idx_var)
        self._emit_i64_const(0)
        self.code.append(op.OP_I64_LT_S)
        self._emit_local_get(idx_var)
        self._emit_local_get(len_var)
        self.code.append(op.OP_I64_GE_S)
        self.code.append(op.OP_I32_OR)
        self.code.extend([op.OP_IF, op.BLOCK_VOID])
        self._emit_trap(op.ERR_INDEX)
        self.code.append(op.OP_END)

        # Compute element base address
        self._emit_local_get(ptr_var)
        self._emit_local_get(idx_var)
        self.code.append(op.OP_I32_WRAP_I64)
        self._emit_i32_const(3)
        self.code.append(op.OP_I32_SHL)
        self.code.append(op.OP_I32_ADD)

    def _emit_boolop(self, bool_op: ast.boolop, values: list[ast.expr]) -> None:
        self._emit_expr(values[0])
        if len(values) == 1:
            return
        self.code.extend([op.OP_IF, op.TYPE_I32])
        self.control_depth += 1
        if isinstance(bool_op, ast.And):
            self._emit_boolop(bool_op, values[1:])
            self.code.append(op.OP_ELSE)
            self._emit_i32_const(0)
        else:
            self._emit_i32_const(1)
            self.code.append(op.OP_ELSE)
            self._emit_boolop(bool_op, values[1:])
        self.code.append(op.OP_END)
        self.control_depth -= 1

    # --- Low-level Instruction Helpers ---
    def _emit_binop_opcode(self, bin_op: ast.operator, typ: str) -> None:
        if typ == "float" and isinstance(bin_op, ast.Div):
            # Guard against 0.0 and -0.0 to match Python's ZeroDivisionError
            rhs = self._alloc_temp(op.TYPE_F64)
            self._emit_local_tee(rhs)
            self.code.append(op.OP_F64_CONST)
            self.code.extend(encode_f64(0.0))
            self.code.append(op.OP_F64_EQ)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self._emit_trap(op.ERR_FLOAT_ZERO_DIV)
            self.code.append(op.OP_END)
            self._emit_local_get(rhs)
            self.code.append(op.OP_F64_DIV)
            return

        if typ == "int" and isinstance(bin_op, (ast.FloorDiv, ast.Mod)):
            rhs = self._alloc_temp(op.TYPE_I64)
            lhs = self._alloc_temp(op.TYPE_I64)
            rem = self._alloc_temp(op.TYPE_I64)

            self._emit_local_set(rhs)
            self._emit_local_set(lhs)

            # Guard against integer division or modulo by zero
            self._emit_local_get(rhs)
            self.code.append(op.OP_I64_EQZ)
            self.code.extend([op.OP_IF, op.BLOCK_VOID])
            self._emit_trap(op.ERR_INT_ZERO_DIV)
            self.code.append(op.OP_END)

            self._emit_local_get(lhs)
            self._emit_local_get(rhs)
            self.code.append(op.OP_I64_REM_S)
            self._emit_local_set(rem)

            if isinstance(bin_op, ast.FloorDiv):
                quot = self._alloc_temp(op.TYPE_I64)
                self._emit_local_get(lhs)
                self._emit_local_get(rhs)
                self.code.append(op.OP_I64_DIV_S)
                self._emit_local_set(quot)

                # Floor toward -infinity if rem != 0 and signs of rem & rhs differ
                self._emit_local_get(rem)
                self._emit_i64_const(0)
                self.code.append(op.OP_I64_NE)
                self._emit_local_get(rem)
                self._emit_local_get(rhs)
                self.code.append(op.OP_I64_XOR)
                self._emit_i64_const(0)
                self.code.append(op.OP_I64_LT_S)
                self.code.append(op.OP_I32_AND)
                self.code.extend([op.OP_IF, op.BLOCK_VOID])
                self._emit_local_get(quot)
                self._emit_i64_const(1)
                self.code.append(op.OP_I64_SUB)
                self._emit_local_set(quot)
                self.code.append(op.OP_END)

                self._emit_local_get(quot)
            else:  # ast.Mod
                # Adjust remainder so its sign matches the divisor (Python rule)
                self._emit_local_get(rem)
                self._emit_i64_const(0)
                self.code.append(op.OP_I64_NE)
                self._emit_local_get(rem)
                self._emit_local_get(rhs)
                self.code.append(op.OP_I64_XOR)
                self._emit_i64_const(0)
                self.code.append(op.OP_I64_LT_S)
                self.code.append(op.OP_I32_AND)
                self.code.extend([op.OP_IF, op.BLOCK_VOID])
                self._emit_local_get(rem)
                self._emit_local_get(rhs)
                self.code.append(op.OP_I64_ADD)
                self._emit_local_set(rem)
                self.code.append(op.OP_END)

                self._emit_local_get(rem)
            return

        if typ == "int":
            mapping = {
                ast.Add: op.OP_I64_ADD,
                ast.Sub: op.OP_I64_SUB,
                ast.Mult: op.OP_I64_MUL,
            }
        else:
            mapping = {
                ast.Add: op.OP_F64_ADD,
                ast.Sub: op.OP_F64_SUB,
                ast.Mult: op.OP_F64_MUL,
            }
        self.code.append(mapping[type(bin_op)])

    def _emit_compare_opcode(self, cmp_op: ast.cmpop, typ: str) -> None:
        if typ == "int":
            mapping = {
                ast.Eq: op.OP_I64_EQ,
                ast.NotEq: op.OP_I64_NE,
                ast.Lt: op.OP_I64_LT_S,
                ast.LtE: op.OP_I64_LE_S,
                ast.Gt: op.OP_I64_GT_S,
                ast.GtE: op.OP_I64_GE_S,
            }
        elif typ == "float":
            mapping = {
                ast.Eq: op.OP_F64_EQ,
                ast.NotEq: op.OP_F64_NE,
                ast.Lt: op.OP_F64_LT,
                ast.LtE: op.OP_F64_LE,
                ast.Gt: op.OP_F64_GT,
                ast.GtE: op.OP_F64_GE,
            }
        else:
            mapping = {
                ast.Eq: op.OP_I32_EQ,
                ast.NotEq: op.OP_I32_NE,
            }
        self.code.append(mapping[type(cmp_op)])

    def _emit_mem_op(self, opcode: int, align: int, offset: int) -> None:
        self.code.append(opcode)
        self.code.extend(encode_uleb128(align))
        self.code.extend(encode_uleb128(offset))

    def _emit_i32_const(self, val: int) -> None:
        self.code.append(op.OP_I32_CONST)
        self.code.extend(encode_sleb128(val))

    def _emit_i64_const(self, val: int) -> None:
        self.code.append(op.OP_I64_CONST)
        self.code.extend(encode_sleb128(val))

    def _emit_local_get(self, idx: int) -> None:
        self.code.append(op.OP_LOCAL_GET)
        self.code.extend(encode_uleb128(idx))

    def _emit_local_set(self, idx: int) -> None:
        self.code.append(op.OP_LOCAL_SET)
        self.code.extend(encode_uleb128(idx))

    def _emit_local_tee(self, idx: int) -> None:
        self.code.append(op.OP_LOCAL_TEE)
        self.code.extend(encode_uleb128(idx))

    def _emit_br(self, depth: int) -> None:
        self.code.append(op.OP_BR)
        self.code.extend(encode_uleb128(depth))

    def _emit_br_if(self, depth: int) -> None:
        self.code.append(op.OP_BR_IF)
        self.code.extend(encode_uleb128(depth))


class WasmEmitter:
    """Emits a complete, standalone WebAssembly binary module for 1+ functions."""

    def __init__(self, checked: CheckedFunction) -> None:
        self.root = checked
        self.all_funcs = [checked, *checked.helpers]
        self.func_indices = {fn.name: idx for idx, fn in enumerate(self.all_funcs)}
        self.func_sigs = {fn.name: (fn.params, fn.return_type) for fn in self.all_funcs}

    def emit(self) -> bytes:
        # 1. Deduplicated Type section + Function-to-Type index mapping
        type_entries: list[bytes] = []
        type_lookup: dict[bytes, int] = {}
        func_type_indices: list[bytes] = []

        for fn in self.all_funcs:
            param_types = [bytes([TYPE_MAP[t]]) for _, t in fn.params]
            result_types = [bytes([TYPE_MAP[fn.return_type]])]
            sig = bytes([op.TYPE_FUNC]) + encode_vec(param_types) + encode_vec(result_types)
            if sig not in type_lookup:
                type_lookup[sig] = len(type_entries)
                type_entries.append(sig)
            func_type_indices.append(encode_uleb128(type_lookup[sig]))

        type_sec = encode_section(op.SEC_TYPE, encode_vec(type_entries))
        func_sec = encode_section(op.SEC_FUNC, encode_vec(func_type_indices))

        # 2. Optional Memory section: shared across entry function and all helpers
        mem_sec = b""
        exports = [
            encode_string(self.root.name) + bytes([op.EXPORT_FUNC]) + encode_uleb128(0),
            encode_string("__pywac_err") + bytes([op.EXPORT_GLOBAL]) + encode_uleb128(0),
        ]
        if self.root.uses_memory:
            mem_limits = b"\x00" + encode_uleb128(1)
            mem_sec = encode_section(op.SEC_MEMORY, encode_vec([mem_limits]))
            exports.append(
                encode_string("memory") + bytes([op.EXPORT_MEMORY]) + encode_uleb128(0)
            )

        # 3. Global section: mutable i32 error code (index 0, initialized to 0)
        err_global = (
            bytes([op.TYPE_I32, 0x01, op.OP_I32_CONST])
            + encode_sleb128(0)
            + bytes([op.OP_END])
        )
        global_sec = encode_section(op.SEC_GLOBAL, encode_vec([err_global]))

        # 4. Export section
        export_sec = encode_section(op.SEC_EXPORT, encode_vec(exports))

        # 5. Code section: emit every function body in order
        code_entries: list[bytes] = []
        for fn in self.all_funcs:
            body = _FunctionBodyEmitter(fn, self.func_indices, self.func_sigs).emit_body()
            code_entries.append(encode_uleb128(len(body)) + body)
        code_sec = encode_section(op.SEC_CODE, encode_vec(code_entries))

        return (
            op.WASM_HEADER
            + type_sec
            + func_sec
            + mem_sec
            + global_sec
            + export_sec
            + code_sec
        )


def emit_wasm(checked: CheckedFunction) -> bytes:
    """Convenience entry point to compile a CheckedFunction (and helpers) to .wasm bytes."""
    return WasmEmitter(checked).emit()