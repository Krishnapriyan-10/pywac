"""WebAssembly binary format constants and instruction opcodes."""

# Magic number (\0asm) + Version 1
WASM_HEADER = b"\x00asm\x01\x00\x00\x00"

# --- Value Types ---
TYPE_I32 = 0x7F      # 32-bit integer (Python bool & linear memory pointers)
TYPE_I64 = 0x7E      # 64-bit integer (Python int)
TYPE_F64 = 0x7C      # 64-bit float   (Python float)
TYPE_FUNC = 0x60     # Function signature marker
BLOCK_VOID = 0x40    # Block/if/loop that returns no value

# --- Section IDs ---
SEC_TYPE = 1         # Function signatures
SEC_FUNC = 3         # Function-to-signature mapping
SEC_MEMORY = 5       # Linear RAM declaration
SEC_GLOBAL = 6       # Module globals (used for runtime error codes)
SEC_EXPORT = 7       # Functions, memory & globals visible to Python/Wasmtime
SEC_CODE = 10        # Actual compiled machine instructions

# --- Export Kinds ---
EXPORT_FUNC = 0x00
EXPORT_MEMORY = 0x02
EXPORT_GLOBAL = 0x03

# --- Runtime Error Codes (stored in global 0 '__pywac_err' before trapping) ---
ERR_NONE = 0
ERR_INT_ZERO_DIV = 1
ERR_FLOAT_ZERO_DIV = 2
ERR_INDEX = 3
ERR_RANGE_STEP = 4
ERR_MEMORY = 5
ERR_MISSING_RETURN = 6
ERR_EMPTY_SEQ = 7
ERR_NEG_EXP = 8
ERR_DOMAIN = 9

# --- Control Flow ---
OP_UNREACHABLE = 0x00
OP_NOP = 0x01
OP_BLOCK = 0x02
OP_LOOP = 0x03
OP_IF = 0x04
OP_ELSE = 0x05
OP_END = 0x0B
OP_BR = 0x0C         # Unconditional jump (break / continue)
OP_BR_IF = 0x0D      # Conditional jump
OP_RETURN = 0x0F
OP_CALL = 0x10
OP_DROP = 0x1A

# --- Local & Global Variables ---
OP_LOCAL_GET = 0x20
OP_LOCAL_SET = 0x21
OP_LOCAL_TEE = 0x22
OP_GLOBAL_GET = 0x23
OP_GLOBAL_SET = 0x24

# --- Linear Memory ---
OP_I32_LOAD = 0x28
OP_I64_LOAD = 0x29
OP_F64_LOAD = 0x2B
OP_I32_STORE = 0x36
OP_I64_STORE = 0x37
OP_F64_STORE = 0x39
OP_MEMORY_SIZE = 0x3F
OP_MEMORY_GROW = 0x40

# --- Constants ---
OP_I32_CONST = 0x41
OP_I64_CONST = 0x42
OP_F64_CONST = 0x44

# --- Boolean & Pointer (i32) Logic / Arithmetic ---
OP_I32_EQZ = 0x45    # Logical NOT
OP_I32_EQ = 0x46
OP_I32_NE = 0x47
OP_I32_LT_S = 0x48
OP_I32_GT_U = 0x4B   # Unsigned greater-than (memory bounds)
OP_I32_ADD = 0x6A
OP_I32_SUB = 0x6B
OP_I32_MUL = 0x6C
OP_I32_AND = 0x71
OP_I32_OR = 0x72
OP_I32_SHL = 0x74    # Bit-shift left  (fast * 8 and * 65536)
OP_I32_SHR_U = 0x76  # Unsigned shift right (fast // 65536)

# --- Integer (i64) Comparisons (returns i32: 0 or 1) ---
OP_I64_EQZ = 0x50
OP_I64_EQ = 0x51
OP_I64_NE = 0x52
OP_I64_LT_S = 0x53   # <
OP_I64_GT_S = 0x55   # >
OP_I64_LE_S = 0x57   # <=
OP_I64_GE_S = 0x59   # >=

# --- Float (f64) Comparisons (returns i32: 0 or 1) ---
OP_F64_EQ = 0x61
OP_F64_NE = 0x62
OP_F64_LT = 0x63
OP_F64_GT = 0x64
OP_F64_LE = 0x65
OP_F64_GE = 0x66

# --- Integer (i64) Arithmetic & Bitwise ---
OP_I64_ADD = 0x7C
OP_I64_SUB = 0x7D
OP_I64_MUL = 0x7E
OP_I64_DIV_S = 0x7F  # Signed division
OP_I64_REM_S = 0x81  # Signed remainder
OP_I64_AND = 0x83    # Bitwise AND (used in binary exponentiation)
OP_I64_XOR = 0x85    # Bitwise XOR (sign check for Python // and %)
OP_I64_SHR_U = 0x88  # Unsigned shift right (used in binary exponentiation)

# --- Float (f64) Arithmetic ---
OP_F64_ABS = 0x99
OP_F64_NEG = 0x9A
OP_F64_SQRT = 0x9F
OP_F64_ADD = 0xA0
OP_F64_SUB = 0xA1
OP_F64_MUL = 0xA2
OP_F64_DIV = 0xA3

# --- Type Conversions ---
OP_I32_WRAP_I64 = 0xA7       # i64 index -> i32 memory offset
OP_I64_EXTEND_I32_U = 0xAD   # bool (i32) -> int (i64)
OP_I64_TRUNC_F64_S = 0xB0    # float -> int
OP_F64_CONVERT_I32_U = 0xB8  # bool (i32) -> float (f64)
OP_F64_CONVERT_I64_S = 0xB9  # int -> float