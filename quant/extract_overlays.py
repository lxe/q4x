#!/usr/bin/env python3
"""Download and pack compact overlay assets for q4x without downloading full 113 GB BF16 models.

Produces:
  1. styletune-lm-head.q4x              (~540 MB) — Q8_0 `lm_head.weight` extracted via HTTP Range
                                                    from Gryphe/Qwen4-35B-A3B-StyleTune
  2. Qwen4-35B-A3B-Uncensored-LoRA.gguf (~107 MB) — AtomicChat rank-1 writer-projection LoRA
  3. openuncensored-edit.safetensors    (~1.3 MB) — Gryphe/OpenUncensored rank-2 writer edit
  4. orcarouter-edit.safetensors        (~3.0 MB) — OrcaRouter rank-3 writer edit extracted via
                                                    HTTP Range SVD from BF16 `blk.1.ple_value.weight`

Usage:
  python3 quant/extract_overlays.py --out-dir /home/lxe/ai/qwen4/overlays
  python3 quant/extract_overlays.py --out-dir /home/lxe/ai/qwen4/overlays --with-orcarouter \
      --base-bf16-dir /home/lxe/ai/qwen4/Qwen4-35B-A3B
"""

import argparse
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE_REPO = "Qwen/Qwen4-35B-A3B"
GRYPHE_REPO = "Gryphe/Qwen4-35B-A3B-StyleTune"
ATOMIC_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
ORCAROUTER_REPO = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
ORCAROUTER_GGUF = "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    for p in (Path.home() / ".cache/huggingface/token", Path.home() / ".huggingface/token"):
        if p.exists():
            val = p.read_text().strip()
            if val:
                return val
    return None


def http_get_bytes(
    url: str,
    start: int | None = None,
    end: int | None = None,
    chunk_mb: int = 16,
    auth: bool = False,
) -> bytes:
    headers = {"User-Agent": "q4x-extract-overlays/1.0"}
    if auth:
        tok = get_hf_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total is not None else None
        out = bytearray()
        t0 = time.time()
        last_log = t0
        while True:
            buf = resp.read(chunk_mb * 1024 * 1024)
            if not buf:
                break
            out.extend(buf)
            now = time.time()
            if total_n and total_n > 20 * 1024 * 1024 and now - last_log >= 2.0:
                pct = 100.0 * len(out) / total_n
                mbps = len(out) / (1024 * 1024) / max(1e-6, now - t0)
                print(f"  {len(out)/(1024*1024):.1f}/{total_n/(1024*1024):.1f} MiB ({pct:.1f}%, {mbps:.1f} MiB/s)", flush=True)
                last_log = now
        return bytes(out)


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def quantize_q8_0_rows(w_f32: np.ndarray) -> bytes:
    """Quantize [rows, cols] f32 matrix to standard GGML/q4x Q8_0 (34 bytes per 32-elem block)."""
    rows, cols = w_f32.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32"
    nb = cols // 32
    blocks = w_f32.reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)  # [rows, nb]
    d = (amax / 127.0).astype(np.float32)
    d_f16 = d.astype(np.float16)
    d_rec = d_f16.astype(np.float32)
    inv_d = np.where(d_rec > 0.0, 1.0 / d_rec, 0.0)
    q = np.rint(blocks * inv_d[:, :, None]).clip(-127, 127).astype(np.int8)

    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:34] = q.view(np.uint8)
    return out.tobytes()


def write_q4x_single_tensor(path: Path, name: str, dtype: str, shape: list[int], payload: bytes, metadata: dict) -> None:
    header = {
        "format": "q4x",
        "version": 1,
        "arch": "qwen4_overlay",
        "profile": "lm_head_q8_0",
        "metadata": metadata,
        "tensors": {
            name: {
                "dtype": dtype,
                "shape": shape,
                "offset": 0,
                "nbytes": len(payload),
            }
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw_prefix_len = 16 + len(hdr_bytes)
    pad = (64 - (raw_prefix_len % 64)) % 64
    tmp = path.with_suffix(".q4x.tmp")
    with open(tmp, "wb") as f:
        f.write(b"Q4X\x00")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.write(payload)
    os.replace(tmp, path)


def extract_styletune_lm_head(out_dir: Path, force: bool) -> Path:
    out_path = out_dir / "styletune-lm-head.q4x"
    if out_path.exists() and not force:
        print(f"[styletune] already exists: {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MiB)")
        return out_path

    print(f"[styletune] locating lm_head.weight in {GRYPHE_REPO}...", flush=True)
    idx_bytes = http_get_bytes(f"https://huggingface.co/{GRYPHE_REPO}/raw/main/model.safetensors.index.json")
    idx = json.loads(idx_bytes.decode("utf-8"))
    shard = idx["weight_map"]["lm_head.weight"]
    shard_url = f"https://huggingface.co/{GRYPHE_REPO}/resolve/main/{shard}"

    hlen = struct.unpack("<Q", http_get_bytes(shard_url, 0, 7))[0]
    hdr = json.loads(http_get_bytes(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
    info = hdr["lm_head.weight"]
    assert info["dtype"] == "BF16", f"unexpected dtype: {info['dtype']}"
    rows, cols = info["shape"]
    s, e = info["data_offsets"]
    data_base = 8 + hlen
    print(f"[styletune] downloading ONLY lm_head.weight ({rows}x{cols} BF16, {(e-s)/(1024*1024):.1f} MiB) from {shard}...", flush=True)
    t0 = time.time()
    raw = http_get_bytes(shard_url, data_base + s, data_base + e - 1)
    assert len(raw) == e - s, f"short read: {len(raw)} != {e-s}"
    print(f"[styletune] downloaded in {time.time()-t0:.1f}s; quantizing to Q8_0...", flush=True)

    t1 = time.time()
    # Chunked quantization to keep peak RAM small
    chunk_rows = 16384
    q8_chunks = []
    u16_all = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        w_f32 = bf16_to_f32(u16_all[r0:r1])
        q8_chunks.append(quantize_q8_0_rows(w_f32))
    q8_payload = b"".join(q8_chunks)
    write_q4x_single_tensor(
        out_path,
        "lm_head.weight",
        "Q8_0",
        [rows, cols],
        q8_payload,
        {
            "source_repo": GRYPHE_REPO,
            "source_shard": shard,
            "overlay_kind": "lm_head",
        },
    )
    print(f"[styletune] wrote {out_path} ({len(q8_payload)/(1024*1024):.1f} MiB Q8_0 in {time.time()-t1:.1f}s)", flush=True)
    return out_path


def download_file(url: str, dst: Path, label: str, force: bool) -> Path:
    if dst.exists() and not force:
        print(f"[{label}] already exists: {dst} ({dst.stat().st_size / (1024*1024):.2f} MiB)")
        return dst
    print(f"[{label}] downloading {url} -> {dst}...", flush=True)
    t0 = time.time()
    data = http_get_bytes(url)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)
    print(f"[{label}] saved {dst} ({len(data)/(1024*1024):.2f} MiB in {time.time()-t0:.1f}s)", flush=True)
    return dst


def write_safetensors_f32(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = path.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for part in payload_parts:
            f.write(part)
    os.replace(tmp, path)


def _parse_gguf_tensor_table(buf: bytes) -> tuple[dict[str, tuple[tuple[int, ...], int, int]], int]:
    assert buf[:4] == b"GGUF", "not a GGUF header"
    off = 4
    _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, off)
    off += 20

    def read_str() -> str:
        nonlocal off
        n = struct.unpack_from("<Q", buf, off)[0]
        off += 8
        s = buf[off : off + n].decode("utf-8", errors="replace")
        off += n
        return s

    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(vt: int) -> None:
        nonlocal off
        if vt in scalar:
            off += scalar[vt]
        elif vt == 8:
            read_str()
        elif vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, off)
            off += 12
            if et in scalar:
                off += scalar[et] * cnt
            else:
                for _ in range(cnt):
                    skip_val(et)
        else:
            raise ValueError(f"unsupported GGUF value type {vt}")

    alignment = 32
    for _ in range(n_kv):
        k = read_str()
        vt = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if k == "general.alignment" and vt == 4:
            alignment = max(1, struct.unpack_from("<I", buf, off)[0])
            off += 4
        else:
            skip_val(vt)

    tmap: dict[str, tuple[tuple[int, ...], int, int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        nd = struct.unpack_from("<I", buf, off)[0]
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", buf, off)
        off += 8 * nd
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tmap[name] = (dims, ttype, toff)
    data_base = ((off + alignment - 1) // alignment) * alignment
    return tmap, data_base


def _load_base_bf16_tensor(key: str, base_bf16_dir: Path | None) -> np.ndarray:
    if base_bf16_dir is not None and (base_bf16_dir / "model.safetensors.index.json").exists():
        idx = json.loads((base_bf16_dir / "model.safetensors.index.json").read_text())
        shard_path = base_bf16_dir / idx["weight_map"][key]
        with open(shard_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            info = hdr[key]
            assert info["dtype"] == "BF16", f"unexpected dtype {info['dtype']} for {key}"
            s, e = info["data_offsets"]
            f.seek(8 + hlen + s)
            raw = f.read(e - s)
        rows, cols = info["shape"]
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols))

    # Fallback: HTTP Range fetch directly from Qwen/Qwen4-35B-A3B
    idx = json.loads(http_get_bytes(f"https://huggingface.co/{BASE_REPO}/raw/main/model.safetensors.index.json").decode("utf-8"))
    shard = idx["weight_map"][key]
    shard_url = f"https://huggingface.co/{BASE_REPO}/resolve/main/{shard}"
    hlen = struct.unpack("<Q", http_get_bytes(shard_url, 0, 7))[0]
    hdr = json.loads(http_get_bytes(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
    info = hdr[key]
    assert info["dtype"] == "BF16", f"unexpected dtype {info['dtype']} for {key}"
    s, e = info["data_offsets"]
    raw = http_get_bytes(shard_url, 8 + hlen + s, 8 + hlen + e - 1)
    rows, cols = info["shape"]
    return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols))


def _dequant_q8_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    n_blocks = (shape[0] * shape[1]) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(shape)


def extract_orcarouter_edit(out_dir: Path, base_bf16_dir: Path | None, force: bool) -> Path:
    """Extract OrcaRouter's exact global rank-3 refusal subspace into edit.safetensors (~3 MB).

    OrcaRouter's GGUF keeps `blk.1.ple_value.weight` in unquantized BF16 (8 MiB) and all 10
    full-attention `attn_output.weight` matrices in Q8_0. Diffing BF16 `ple_value` recovers the
    exact orthonormal basis U3 [2048, 3] (235x SNR above the BF16 floor), which is cross-checked
    against `blk.19.attn_output.weight` (Q8_0) to verify shared-subspace cosine > 0.9999.
    """
    out_path = out_dir / "orcarouter-edit.safetensors"
    if out_path.exists() and not force:
        print(f"[orcarouter] already exists: {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB)")
        return out_path

    gguf_url = f"https://huggingface.co/{ORCAROUTER_REPO}/resolve/main/{ORCAROUTER_GGUF}"
    print(f"[orcarouter] reading GGUF header from {ORCAROUTER_REPO}/{ORCAROUTER_GGUF}...", flush=True)
    hdr_buf = http_get_bytes(gguf_url, 0, 12 * 1024 * 1024 - 1, auth=True)
    tmap, data_base = _parse_gguf_tensor_table(hdr_buf)

    dims, ttype, toff = tmap["blk.1.ple_value.weight"]
    assert ttype == 30, f"expected BF16 (30) for blk.1.ple_value.weight, got {ttype}"
    ple_nbytes = dims[0] * dims[1] * 2
    print(f"[orcarouter] fetching BF16 blk.1.ple_value.weight ({ple_nbytes/(1024*1024):.1f} MiB)...", flush=True)
    raw_ple = http_get_bytes(gguf_url, data_base + toff, data_base + toff + ple_nbytes - 1, auth=True)
    w_orca_ple = bf16_to_f32(np.frombuffer(raw_ple, dtype=np.uint16).reshape(dims[1], dims[0]))
    w_base_ple = _load_base_bf16_tensor("model.language_model.layers.1.ple.value_proj.weight", base_bf16_dir)

    dw = (w_orca_ple - w_base_ple).astype(np.float64)
    u, s, vt = np.linalg.svd(dw, full_matrices=False)
    snr = float(s[2] / max(1e-12, s[3]))
    print(f"[orcarouter] BF16 ple_value top-6 S: {np.round(s[:6], 5)} (rank-3 SNR={snr:.1f}x)", flush=True)
    assert snr > 50.0, f"unexpectedly low rank-3 SNR={snr:.1f}"

    u3 = u[:, :3].astype(np.float32)  # [2048, 3]
    for j in range(3):
        p = u3[:, j].astype(np.float64) @ w_base_ple.astype(np.float64)
        cos_v = float(np.dot(-vt[j], p) / (np.linalg.norm(p) + 1e-12))
        alpha = float(s[j] / (np.linalg.norm(p) + 1e-12))
        print(f"  dir {j}: cos(-v, u^T W)={cos_v:+.6f}, alpha={alpha:.6f}", flush=True)
        assert abs(cos_v) > 0.9999 and abs(alpha - 1.0) < 0.01

    # Cross-check against L19 attn_output (Q8_0) to verify identical global 3D subspace
    adims, attype, atoff = tmap["blk.19.attn_output.weight"]
    assert attype == 8, f"expected Q8_0 (8) for blk.19.attn_output.weight, got {attype}"
    anbytes = (adims[0] * adims[1] // 32) * 34
    raw_a19 = http_get_bytes(gguf_url, data_base + atoff, data_base + atoff + anbytes - 1, auth=True)
    w_orca_a19 = _dequant_q8_0(raw_a19, (adims[1], adims[0]))
    w_base_a19 = _load_base_bf16_tensor("model.language_model.layers.19.self_attn.o_proj.weight", base_bf16_dir)
    ua19, _, _ = np.linalg.svd((w_orca_a19 - w_base_a19).astype(np.float64), full_matrices=False)
    pcos = np.linalg.svd(u3.astype(np.float64).T @ ua19[:, :3], compute_uv=False)
    rem = float(np.linalg.norm(u3.T @ w_orca_a19) / np.linalg.norm(u3.T @ w_base_a19))
    print(f"[orcarouter] L19 attn_output cross-check: pcos={np.round(pcos, 6)}, residual={rem:.5f}", flush=True)
    assert float(np.min(pcos)) > 0.9999 and rem < 0.02

    # Re-orthonormalize U3 in f64 -> f32 and pack all 122 writer keys (82 runtime sites)
    q_orth, _ = np.linalg.qr(u3.astype(np.float64))
    u3_f32 = q_orth[:, :3].astype(np.float32)
    s_one = np.array([1.0], dtype=np.float32)

    stems = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
    ]
    for layer in range(40):
        if layer % 4 == 3:
            stems.append(f"model.language_model.layers.{layer}.self_attn.o_proj.weight")
        else:
            stems.append(f"model.language_model.layers.{layer}.linear_attn.out_proj.weight")
        stems.append(f"model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight")
        stems.append(f"model.language_model.layers.{layer}.mlp.experts.down_proj")

    tensors: dict[str, np.ndarray] = {}
    for stem in stems:
        tensors[f"{stem}.B"] = u3_f32
        tensors[f"{stem}.s"] = s_one

    write_safetensors_f32(
        out_path,
        tensors,
        {
            "format": "pt",
            "source_repo": ORCAROUTER_REPO,
            "source_file": ORCAROUTER_GGUF,
            "rank": "3",
            "description": (
                "Per edited tensor: <name>.B = basis [2048, 3] (fp32), <name>.s = strength (1.0). "
                "Edit: W' = W - s * B B^T W on the output (hidden) dimension. "
                "Extracted via exact BF16 SVD from orcarouter/Qwen4-35B-A3B-abliterated-GGUF."
            ),
        },
    )
    print(f"[orcarouter] wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB, {len(stems)} tensors)", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract compact q4x overlay assets")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--with-orcarouter", action="store_true", help="Also extract OrcaRouter rank-3 edit (requires HF access to gated repo)")
    ap.add_argument("--base-bf16-dir", type=Path, default=None, help="Optional local Qwen4-35B-A3B BF16 dir for OrcaRouter diff")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extract_styletune_lm_head(args.out_dir, args.force)
    download_file(
        f"https://huggingface.co/{ATOMIC_REPO}/resolve/main/Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        args.out_dir / "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "atomicchat",
        args.force,
    )
    download_file(
        f"https://huggingface.co/{GRYPHE_REPO}/resolve/main/edit.safetensors",
        args.out_dir / "openuncensored-edit.safetensors",
        "openuncensored",
        args.force,
    )
    if args.with_orcarouter:
        extract_orcarouter_edit(args.out_dir, args.base_bf16_dir, args.force)
    print("[done] overlay assets ready in", args.out_dir)


if __name__ == "__main__":
    main()
