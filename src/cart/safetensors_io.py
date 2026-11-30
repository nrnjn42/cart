"""Spec-compliant .safetensors reader and writer with BF16/F16/F32/F64 support.

Uses NumPy when available for fast vectorized math, with a pure-Python fallback
so structural and lightweight audits work even in minimal stdlib environments.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised in bare stdlib envs
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


MAX_HEADER_SIZE = 100 * 1024 * 1024  # 100 MB cap per safetensors spec

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class TensorInfo:
    """Metadata for one tensor inside a .safetensors header."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    @property
    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n


@dataclass(frozen=True)
class SafetensorsHeader:
    """Parsed .safetensors header without loading raw tensor buffers."""

    header_size: int
    data_start: int
    tensors: dict[str, TensorInfo]
    metadata: dict[str, str]


def read_header(path: str | Path) -> SafetensorsHeader:
    """Read only the JSON header from a .safetensors file."""
    file_path = Path(path)
    with file_path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {file_path}")
        (header_size,) = struct.unpack("<Q", raw_len)
        if header_size > MAX_HEADER_SIZE:
            raise ValueError(
                f"Safetensors header size {header_size} exceeds 100 MB limit: {file_path}"
            )
        header_bytes = f.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError(f"Truncated safetensors header: {file_path}")

    raw_header: dict[str, Any] = json.loads(header_bytes.decode("utf-8"))
    metadata = dict(raw_header.pop("__metadata__", {}) or {})
    tensors: dict[str, TensorInfo] = {}
    for name, info in raw_header.items():
        offsets = info["data_offsets"]
        tensors[name] = TensorInfo(
            name=name,
            dtype=str(info["dtype"]),
            shape=tuple(int(d) for d in info["shape"]),
            data_offsets=(int(offsets[0]), int(offsets[1])),
        )
    return SafetensorsHeader(
        header_size=header_size,
        data_start=8 + header_size,
        tensors=tensors,
        metadata=metadata,
    )


def _decode_bf16_stdlib(buf: bytes) -> list[float]:
    count = len(buf) // 2
    u16s = struct.unpack(f"<{count}H", buf)
    out: list[float] = []
    for val in u16s:
        u32 = val << 16
        out.append(struct.unpack("<f", struct.pack("<I", u32))[0])
    return out


def _decode_buffer_to_flat_floats(buf: bytes, dtype: str) -> Any:
    """Decode tensor bytes into a 1D float32 numpy array (or Python list[float])."""
    if HAS_NUMPY:
        if dtype == "F32":
            return np.frombuffer(buf, dtype="<f4").astype(np.float32, copy=False)
        if dtype == "F64":
            return np.frombuffer(buf, dtype="<f8").astype(np.float32)
        if dtype == "F16":
            return np.frombuffer(buf, dtype="<f2").astype(np.float32)
        if dtype == "BF16":
            # NumPy has no native bfloat16; BF16 is the top 16 bits of IEEE-754 float32,
            # so zero-extending into the low 16 bits (<< 16) decodes it losslessly.
            u16 = np.frombuffer(buf, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise ValueError(f"Unsupported float dtype for tensor math: {dtype}")

    if dtype == "F32":
        return list(struct.unpack(f"<{len(buf) // 4}f", buf))
    if dtype == "F64":
        return list(struct.unpack(f"<{len(buf) // 8}d", buf))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(buf) // 2}e", buf))
    if dtype == "BF16":
        return _decode_bf16_stdlib(buf)
    raise ValueError(f"Unsupported float dtype for tensor math: {dtype}")


def _reshape_list(flat: list[float], shape: tuple[int, ...]) -> Any:
    if len(shape) == 1:
        return flat
    if len(shape) == 2:
        rows, cols = shape
        return [flat[i * cols : (i + 1) * cols] for i in range(rows)]
    # General recursive reshape for ND tensors in stdlib fallback
    stride = math.prod(shape[1:])
    return [
        _reshape_list(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def read_tensors(
    path: str | Path,
    names: list[str] | None = None,
) -> tuple[SafetensorsHeader, dict[str, Any]]:
    """Load selected (or all) float tensors as float32 arrays (or nested lists)."""
    file_path = Path(path)
    header = read_header(file_path)
    target_names = list(header.tensors.keys()) if names is None else names

    arrays: dict[str, Any] = {}
    with file_path.open("rb") as f:
        for name in target_names:
            info = header.tensors[name]
            start, end = info.data_offsets
            expected_len = end - start
            if start < 0 or expected_len < 0:
                raise ValueError(
                    f"Invalid tensor offsets {(start, end)} for {name!r} in {file_path}"
                )
            f.seek(header.data_start + start)
            buf = f.read(expected_len)
            if len(buf) != expected_len:
                raise ValueError(
                    f"Truncated tensor {name!r} in {file_path}: "
                    f"expected {expected_len} bytes, got {len(buf)}"
                )
            flat = _decode_buffer_to_flat_floats(buf, info.dtype)
            if HAS_NUMPY:
                arrays[name] = flat.reshape(info.shape)
            else:
                arrays[name] = _reshape_list(flat, info.shape)
    return header, arrays


def _flatten_values(data: Any) -> tuple[tuple[int, ...], list[float]]:
    if HAS_NUMPY and isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float32)
        return tuple(int(d) for d in arr.shape), arr.ravel().tolist()

    def _infer(obj: Any) -> tuple[tuple[int, ...], list[float]]:
        if isinstance(obj, (int, float)):
            return (), [float(obj)]
        if not isinstance(obj, (list, tuple)):
            raise TypeError(f"Unsupported tensor container: {type(obj)}")
        if len(obj) == 0:
            return (0,), []
        sub_shapes = []
        flat: list[float] = []
        for item in obj:
            s, f = _infer(item)
            sub_shapes.append(s)
            flat.extend(f)
        if len(set(sub_shapes)) != 1:
            raise ValueError("Ragged tensor rows are not allowed")
        return (len(obj),) + sub_shapes[0], flat

    return _infer(data)


def _encode_flat_floats(flat: list[float], dtype: str) -> bytes:
    if dtype == "F32":
        return struct.pack(f"<{len(flat)}f", *flat)
    if dtype == "F16":
        return struct.pack(f"<{len(flat)}e", *flat)
    if dtype == "BF16":
        u16s: list[int] = []
        # NumPy lacks native bfloat16; apply RNE rounding on finite/Inf values and
        # preserve NaNs with the quiet bit set so RNE carry cannot turn NaN into Inf/0.0.
        for val in flat:
            (u32,) = struct.unpack("<I", struct.pack("<f", float(val)))
            if (u32 & 0x7FFFFFFF) > 0x7F800000:
                u16s.append(((u32 >> 16) | 0x0040) & 0xFFFF)
            else:
                rounding = 0x7FFF + ((u32 >> 16) & 1)
                u16s.append(((u32 + rounding) >> 16) & 0xFFFF)
        return struct.pack(f"<{len(u16s)}H", *u16s)
    raise ValueError(f"Unsupported output dtype: {dtype}")


def _encode_tensor_bytes(data: Any, dtype: str) -> tuple[tuple[int, ...], bytes]:
    """Encode a numpy array or nested list directly to little-endian tensor bytes."""
    if HAS_NUMPY and isinstance(data, np.ndarray):
        shape = tuple(int(d) for d in data.shape)
        if dtype == "F32":
            return shape, np.ascontiguousarray(data, dtype="<f4").tobytes()
        if dtype == "F16":
            return shape, np.ascontiguousarray(data, dtype="<f2").tobytes()
        if dtype == "BF16":
            # Bit-pack float32 -> BF16 via RNE, masking NaNs so rounding carry never
            # overflows quiet/signaling NaN payloads into +Inf or +0.0.
            f32 = np.ascontiguousarray(data, dtype="<f4")
            u32 = f32.view(np.uint32)
            is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
            safe_u32 = np.where(is_nan, np.uint32(0), u32)
            rounding = np.uint32(0x7FFF) + ((safe_u32 >> np.uint32(16)) & np.uint32(1))
            rounded = ((safe_u32 + rounding) >> np.uint32(16)).astype("<u2")
            nan_bf16 = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2")
            bf16 = np.where(is_nan, nan_bf16, rounded).astype("<u2", copy=False)
            return shape, bf16.tobytes()
        raise ValueError(f"Unsupported output dtype: {dtype}")

    shape, flat = _flatten_values(data)
    return shape, _encode_flat_floats(flat, dtype)


def write_safetensors(
    path: str | Path,
    tensors: dict[str, Any],
    *,
    dtype: str = "F32",
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid .safetensors file from numpy arrays or nested float lists."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        shape, raw = _encode_tensor_bytes(tensors[name], dtype)
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return out_path
