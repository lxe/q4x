"""Q4X v1 binary container reader/writer and quantization packing primitives.

Matches frozen Q4X v1 wire format (#14 / #16) bit-for-bit:
  [0..4]      Magic: b"Q4X\\0"
  [4..8]      Version: 1u32 LE
  [8..16]     Header JSON byte length: H (u64 LE)
  [16..16+H]  UTF-8 JSON header
  data_base = ((16 + H) + 63) & ~63   (zero-padded to 64 B)
  [data_base..EOF]  64-byte-aligned tensor payloads

Header JSON:
  {
    "format": "q4x",
    "version": 1,
    "arch": "qwen4_moe" | "qwen4_dflash2" | "qwen4_ple",
    "model_type": "qwen4_moe" | "qwen4_dflash2" | "qwen4_ple",
    "profile": "...",
    "config": { ... },
    "external_assets": { ... },
    "metadata": { ... },
    "tensors": {
      "<exact_hf_name>": {
        "dtype": "BF16" | "F16" | "F32" | "I64" | "Q8_0" | "Q8_0_GPU" | "TRELLIS" | "INT4_G128",
        "shape": [...],
        "offset": 0,
        "nbytes": 123456,
        "meta": { ... }   // present for TRELLIS / INT4_G128
      }
    }
  }
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Optional, Sequence

import numpy as np
import torch

Q4X_MAGIC = b"Q4X\x00"
Q4X_VERSION = 1
Q4X_PREFIX_LEN = 16
Q4X_ALIGN = 64


def align_up(n: int, align: int = Q4X_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def q8_0_nbytes(shape: Sequence[int]) -> int:
    k = int(shape[-1])
    assert k % 32 == 0, f"Q8_0 requires last dim divisible by 32, got {shape}"
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows * (k // 32) * 34


def trellis_matrix_nbytes(k2: int, n: int, k: int) -> int:
    assert k % 128 == 0 and n % 128 == 0, f"TRELLIS requires K,N % 128 == 0, got N={n}, K={k}"
    return (k // 16) * (n // 16) * 16 * k2 + 2 * k + 2 * n


def trellis_nbytes(shape: Sequence[int], k2: int, k2_per_expert: Optional[Sequence[int]] = None) -> int:
    if len(shape) == 2:
        n, k = int(shape[0]), int(shape[1])
        return trellis_matrix_nbytes(k2, n, k)
    if len(shape) == 3:
        e, n, k = int(shape[0]), int(shape[1]), int(shape[2])
        if k2_per_expert is not None:
            assert len(k2_per_expert) == e
            return sum(trellis_matrix_nbytes(int(b), n, k) for b in k2_per_expert)
        return e * trellis_matrix_nbytes(k2, n, k)
    raise ValueError(f"Unsupported TRELLIS shape: {shape}")


def int4_g128_matrix_nbytes(n: int, k: int, symmetric: bool = True, hadamard: bool = False) -> int:
    assert k % 128 == 0, f"INT4_G128 requires K % 128 == 0, got K={k}"
    nb = n * (k // 2) + n * (k // 128) * 2
    if not symmetric:
        nb += n * (k // 128) * 2
    if hadamard:
        nb += k * 2
    return nb


def int4_g128_nbytes(shape: Sequence[int], symmetric: bool = True, hadamard: bool = False) -> int:
    if len(shape) == 2:
        return int4_g128_matrix_nbytes(int(shape[0]), int(shape[1]), symmetric, hadamard)
    if len(shape) == 3:
        return int(shape[0]) * int4_g128_matrix_nbytes(int(shape[1]), int(shape[2]), symmetric, hadamard)
    raise ValueError(f"Unsupported INT4_G128 shape: {shape}")


def tensor_nbytes(dtype: str, shape: Sequence[int], meta: Optional[Dict[str, Any]] = None) -> int:
    numel = 1
    for d in shape:
        numel *= int(d)
    if dtype in ("BF16", "F16"):
        return numel * 2
    if dtype == "F32":
        return numel * 4
    if dtype == "I64":
        return numel * 8
    if dtype in ("Q8_0", "Q8_0_GPU"):
        return q8_0_nbytes(shape)
    if dtype == "TRELLIS":
        assert meta is not None and ("k2" in meta or "k2_per_expert" in meta)
        return trellis_nbytes(shape, int(meta.get("k2", 0)), meta.get("k2_per_expert"))
    if dtype == "INT4_G128":
        assert meta is not None
        return int4_g128_nbytes(
            shape,
            symmetric=bool(meta.get("symmetric", True)),
            hadamard=bool(meta.get("hadamard", False)),
        )
    raise ValueError(f"Unknown Q4X dtype: {dtype}")


def quantize_q8_0(t: torch.Tensor) -> bytes:
    """Quantize a tensor of shape [..., K] (K % 32 == 0) into standard ggml Q8_0 bytes.

    Each 32-element block is 34 bytes: f16 scale d (2B LE) + 32 x int8 qs (32B).
    """
    k = t.shape[-1]
    assert k % 32 == 0, f"Q8_0 requires last dim % 32 == 0, got {tuple(t.shape)}"
    x = t.detach().to(torch.float32).reshape(-1, 32)
    amax = x.abs().amax(dim=1)
    d_f16 = (amax / 127.0).to(torch.float16)
    d_f32 = d_f16.to(torch.float32)
    inv_d = torch.where(d_f32 > 0, 1.0 / d_f32, torch.zeros_like(d_f32))
    q = torch.round(x * inv_d.unsqueeze(1)).clamp(-127, 127).to(torch.int8)

    d_bytes = d_f16.cpu().numpy().view(np.uint8).reshape(-1, 2)
    q_bytes = q.cpu().numpy().view(np.uint8).reshape(-1, 32)
    packed = np.empty((d_bytes.shape[0], 34), dtype=np.uint8)
    packed[:, :2] = d_bytes
    packed[:, 2:] = q_bytes
    return packed.tobytes()


def dequantize_q8_0(raw: bytes | memoryview, shape: Sequence[int]) -> torch.Tensor:
    """Dequantize standard ggml Q8_0 bytes back to float32 tensor of given shape."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    out = (qs * d).reshape(tuple(shape))
    return torch.from_numpy(out)


def tensor_to_raw_bytes(t: torch.Tensor, dtype: str) -> bytes:
    """Serialize a dense tensor into raw little-endian bytes for BF16/F16/F32/I64."""
    t_cpu = t.detach().cpu().contiguous()
    if dtype == "BF16":
        return t_cpu.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    if dtype == "F16":
        return t_cpu.to(torch.float16).numpy().tobytes()
    if dtype == "F32":
        return t_cpu.to(torch.float32).numpy().tobytes()
    if dtype == "I64":
        return t_cpu.to(torch.int64).numpy().tobytes()
    raise ValueError(f"Unsupported dense dtype: {dtype}")


def pack_int4_g128(
    qweight_int: torch.Tensor,
    scales_f16: torch.Tensor,
    zeros_f16: Optional[torch.Tensor] = None,
    suh_f16: Optional[torch.Tensor] = None,
) -> bytes:
    """Pack INT4 group-128 weights for a [N, K] matrix.

    qweight_int: uint8/int8 tensor in [0, 15] of shape [N, K] (for symmetric, q + 8).
    scales_f16: float16 [N, K // 128].
    """
    q = qweight_int.detach().cpu().to(torch.uint8).contiguous()
    assert q.ndim == 2 and q.shape[1] % 128 == 0
    lo = q[:, 0::2] & 0x0F
    hi = (q[:, 1::2] & 0x0F) << 4
    packed = (lo | hi).numpy().tobytes()
    parts = [packed, scales_f16.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()]
    if zeros_f16 is not None:
        parts.append(zeros_f16.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
    if suh_f16 is not None:
        parts.append(suh_f16.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
    return b"".join(parts)


@dataclass
class TensorSpec:
    name: str
    dtype: str
    shape: List[int]
    nbytes: int
    meta: Optional[Dict[str, Any]] = None
    offset: int = 0


class StreamingQ4xWriter:
    """Single-pass, 64-byte-aligned Q4X v1 (#14) streaming writer with atomic rename."""

    def __init__(
        self,
        out_path: str,
        arch: str,
        profile: str,
        specs: List[TensorSpec],
        config: Optional[Dict[str, Any]] = None,
        external_assets: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.out_path = out_path
        self.tmp_path = out_path + ".tmp"
        self.specs = specs
        self.spec_by_name: Dict[str, TensorSpec] = {}

        cur = 0
        tensors_map: Dict[str, Dict[str, Any]] = {}
        for s in self.specs:
            cur = align_up(cur, Q4X_ALIGN)
            s.offset = cur
            self.spec_by_name[s.name] = s
            entry: Dict[str, Any] = {
                "dtype": s.dtype,
                "shape": [int(d) for d in s.shape],
                "offset": int(s.offset),
                "nbytes": int(s.nbytes),
            }
            if s.meta is not None:
                entry["meta"] = s.meta
            tensors_map[s.name] = entry
            cur += int(s.nbytes)
        self.total_data_bytes = cur

        header_obj: Dict[str, Any] = {
            "format": "q4x",
            "version": Q4X_VERSION,
            "arch": arch,
            "model_type": arch,
            "profile": profile,
            "metadata": metadata or {},
            "tensors": tensors_map,
        }
        if config is not None:
            header_obj["config"] = config
        if external_assets is not None:
            header_obj["external_assets"] = external_assets

        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        self.header_len = len(header_bytes)
        self.data_base = align_up(Q4X_PREFIX_LEN + self.header_len, Q4X_ALIGN)
        self.total_file_bytes = self.data_base + self.total_data_bytes

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self._fp: Optional[BinaryIO] = open(self.tmp_path, "wb")
        self._fp.write(Q4X_MAGIC)
        self._fp.write(struct.pack("<IQ", Q4X_VERSION, self.header_len))
        self._fp.write(header_bytes)
        pad = self.data_base - (Q4X_PREFIX_LEN + self.header_len)
        if pad:
            self._fp.write(b"\x00" * pad)
        self._written: Dict[str, int] = {}

    def write_tensor(self, name: str, payload: bytes | memoryview) -> None:
        assert self._fp is not None
        spec = self.spec_by_name[name]
        assert len(payload) == spec.nbytes, (
            f"Tensor {name}: expected {spec.nbytes} bytes, got {len(payload)}"
        )
        self._fp.seek(self.data_base + spec.offset)
        self._fp.write(payload)
        self._written[name] = len(payload)

    def write_tensor_slice(self, name: str, byte_offset_in_tensor: int, payload: bytes | memoryview) -> None:
        """Write a contiguous sub-slice (e.g. one expert) directly into a pre-allocated tensor."""
        assert self._fp is not None
        spec = self.spec_by_name[name]
        end = byte_offset_in_tensor + len(payload)
        assert end <= spec.nbytes, f"Tensor {name}: slice end {end} > {spec.nbytes}"
        self._fp.seek(self.data_base + spec.offset + byte_offset_in_tensor)
        self._fp.write(payload)
        self._written[name] = self._written.get(name, 0) + len(payload)

    def commit(self) -> None:
        assert self._fp is not None
        missing = [s.name for s in self.specs if self._written.get(s.name, 0) != s.nbytes]
        if missing:
            raise RuntimeError(f"Incomplete Q4X write; missing/partial tensors ({len(missing)}): {missing[:5]}")
        self._fp.seek(self.total_file_bytes)
        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._fp.close()
        self._fp = None
        os.replace(self.tmp_path, self.out_path)

    def abort(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
        if os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)


class Q4xReader:
    """Zero-copy mmap reader & verifier for Q4X v1 (#14) files."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fp = open(path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        magic = self._mm[:4]
        if magic != Q4X_MAGIC:
            raise ValueError(f"Bad Q4X magic: {magic!r}")
        version, header_len = struct.unpack("<IQ", self._mm[4:16])
        if version != Q4X_VERSION:
            raise ValueError(f"Unsupported Q4X version: {version}")
        self.version = version
        self.header = json.loads(self._mm[16 : 16 + header_len].decode("utf-8"))
        self.data_base = align_up(Q4X_PREFIX_LEN + header_len, Q4X_ALIGN)
        self.tensors: Dict[str, Dict[str, Any]] = self.header["tensors"]

    def raw_bytes(self, name: str) -> memoryview:
        t = self.tensors[name]
        start = self.data_base + int(t["offset"])
        end = start + int(t["nbytes"])
        return memoryview(self._mm)[start:end]

    def load_tensor_f32(self, name: str) -> torch.Tensor:
        t = self.tensors[name]
        raw = self.raw_bytes(name)
        dt = t["dtype"]
        shape = tuple(t["shape"])
        if dt == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).copy()
            return torch.from_numpy(arr).view(torch.bfloat16).to(torch.float32).reshape(shape)
        if dt == "F16":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).to(torch.float32).reshape(shape)
        if dt == "F32":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)
        if dt == "I64":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.int64).copy()).reshape(shape)
        if dt == "Q8_0":
            return dequantize_q8_0(raw, shape)
        raise NotImplementedError(f"load_tensor_f32 does not directly decode {dt}")

    def verify_integrity(self) -> Dict[str, Any]:
        file_size = len(self._mm)
        by_dtype: Dict[str, int] = {}
        count_by_dtype: Dict[str, int] = {}
        for name, t in self.tensors.items():
            off = int(t["offset"])
            nb = int(t["nbytes"])
            assert off % Q4X_ALIGN == 0, f"{name} offset {off} not 64B-aligned"
            assert self.data_base + off + nb <= file_size, f"{name} exceeds EOF"
            expected = tensor_nbytes(t["dtype"], t["shape"], t.get("meta"))
            assert nb == expected, f"{name} nbytes {nb} != expected {expected}"
            dt = t["dtype"]
            by_dtype[dt] = by_dtype.get(dt, 0) + nb
            count_by_dtype[dt] = count_by_dtype.get(dt, 0) + 1
        return {
            "file_size": file_size,
            "num_tensors": len(self.tensors),
            "bytes_by_dtype": by_dtype,
            "count_by_dtype": count_by_dtype,
        }

    def close(self) -> None:
        self._mm.close()
        self._fp.close()
