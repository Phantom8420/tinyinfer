# DRAFT - research code, results unreviewed.
"""Minimal safetensors reader.

File layout: u64 little-endian header length N, N bytes of JSON mapping each tensor name to
{dtype, shape, data_offsets: [begin, end)}, then the data. Offsets are relative to the data start.
"""
import json
import math
from pathlib import Path

import numpy as np

# bf16 has no NumPy dtype: read as u16, widened in to_float32.
_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}


def to_float32(raw, dtype):
    if dtype == "BF16":  # bf16 is the top half of an IEEE f32, so widening is an exact shift
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32)


def load_float32(path):
    """Return {name: float32 array}. The file is memory-mapped; only the widened copies are kept."""
    size = Path(path).stat().st_size
    if size < 8:
        raise ValueError("file too short for a safetensors header")
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n > size - 8:
            raise ValueError(f"header length {n} exceeds file size {size}")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n) if size > 8 + n else np.empty(0, np.uint8)

    out, cursor = {}, 0
    for name, t in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
        if t["dtype"] not in _DTYPES:
            raise ValueError(f"{name}: unsupported dtype {t['dtype']}")
        dtype = np.dtype(_DTYPES[t["dtype"]])
        begin, end = t["data_offsets"]
        if begin != cursor:  # the format forbids holes and overlaps
            raise ValueError(f"{name}: starts at {begin}, expected {cursor}")
        if any(d < 0 for d in t["shape"]) or end - begin != math.prod(t["shape"]) * dtype.itemsize:
            raise ValueError(f"{name}: {end - begin} bytes do not match shape {t['shape']}")
        if end > data.size:
            raise ValueError(f"{name}: data ends past the end of the file")
        raw = np.frombuffer(data[begin:end].tobytes(), dtype=dtype).reshape(t["shape"])
        out[name] = to_float32(raw, t["dtype"])
        cursor = end
    if cursor != data.size:
        raise ValueError("trailing bytes after the last tensor")
    return out
