"""Binary encoding helpers for WebAssembly sections and primitives."""

import struct


def encode_uleb128(value: int) -> bytes:
    """Encodes a non-negative integer into unsigned LEB128 bytes."""
    if value < 0:
        raise ValueError(f"ULEB128 requires a non-negative int, got {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value != 0:
            byte |= 0x80
        out.append(byte)
        if value == 0:
            break
    return bytes(out)


def encode_sleb128(value: int) -> bytes:
    """Encodes a signed integer into signed LEB128 bytes."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        sign_bit = byte & 0x40
        if (value == 0 and sign_bit == 0) or (value == -1 and sign_bit != 0):
            out.append(byte)
            break
        out.append(byte | 0x80)
    return bytes(out)


def encode_f64(value: float) -> bytes:
    """Encodes a Python float into 8-byte little-endian IEEE 754 format."""
    return struct.pack("<d", value)


def encode_string(text: str) -> bytes:
    """Encodes a UTF-8 string prefixed by its byte length."""
    raw = text.encode("utf-8")
    return encode_uleb128(len(raw)) + raw


def encode_vec(items: list[bytes]) -> bytes:
    """Encodes a WebAssembly vector (item count followed by concatenated bytes)."""
    return encode_uleb128(len(items)) + b"".join(items)


def encode_section(section_id: int, payload: bytes) -> bytes:
    """Wraps a payload with its section ID and byte length."""
    return bytes([section_id]) + encode_uleb128(len(payload)) + payload