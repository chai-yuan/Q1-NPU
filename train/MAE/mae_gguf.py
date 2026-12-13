#!/usr/bin/env python3
"""Export trained Q1MAE PyTorch checkpoints (.pt) to Q1_0 GGUF v3 files.

Matches Q1-NPU's GGUF v3 Q1_0 format (group size 128, 18 bytes/block:
2B little-endian FP16 scale + 16B packed sign bits, bit=1 -> +1, bit=0 -> -1).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from mae_torch import MAEConfig

GROUP = 128
ALIGNMENT = 32

META_U32 = 4
META_F32 = 6
META_BOOL = 7
META_STRING = 8

TENSOR_F32 = 0
TENSOR_Q1_0 = 41


class GGUFWriter:
    def __init__(self) -> None:
        self.kvs = []
        self.tensors = []

    @staticmethod
    def _string(value: str) -> bytes:
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def _add(self, key: str, value_type: int, payload: bytes) -> None:
        self.kvs.append((key, value_type, payload))

    def add_u32(self, key: str, value: int) -> None:
        self._add(key, META_U32, struct.pack("<I", int(value)))

    def add_f32(self, key: str, value: float) -> None:
        self._add(key, META_F32, struct.pack("<f", float(value)))

    def add_bool(self, key: str, value: bool) -> None:
        self._add(key, META_BOOL, struct.pack("<B", int(bool(value))))

    def add_string(self, key: str, value: str) -> None:
        self._add(key, META_STRING, self._string(value))

    def add_tensor(self, name: str, dims, tensor_type: int, payload: bytes) -> None:
        dims = tuple(int(d) for d in dims)
        if tensor_type == TENSOR_Q1_0:
            if len(dims) != 2 or dims[0] % GROUP != 0:
                raise ValueError(f"{name}: Q1_0 tensor dims must be [128*n, rows], got {dims}")
            expected = dims[1] * (dims[0] // GROUP) * 18
        elif tensor_type == TENSOR_F32:
            expected = int(np.prod(dims)) * 4
        else:
            raise ValueError(f"{name}: unsupported tensor type {tensor_type}")
        if len(payload) != expected:
            raise ValueError(f"{name}: payload {len(payload)}B != expected {expected}B")
        self.tensors.append((name, dims, tensor_type, bytes(payload)))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kvs))
        metadata = bytearray()
        for key, value_type, payload in self.kvs:
            metadata += self._string(key) + struct.pack("<I", value_type) + payload

        infos = bytearray()
        data = bytearray()
        offset = 0
        for name, dims, tensor_type, payload in self.tensors:
            pad = (-offset) % ALIGNMENT
            data += b"\0" * pad
            offset += pad
            infos += self._string(name)
            infos += struct.pack("<I", len(dims))
            infos += struct.pack("<" + "Q" * len(dims), *dims)
            infos += struct.pack("<IQ", tensor_type, offset)
            data += payload
            offset += len(payload)

        info_end = len(header) + len(metadata) + len(infos)
        data_pad = (-info_end) % ALIGNMENT
        with open(path, "wb") as f:
            f.write(header)
            f.write(metadata)
            f.write(infos)
            f.write(b"\0" * data_pad)
            f.write(data)


def pack_q1_0(weight: np.ndarray):
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q1_0 weight must be 2D, got shape {w.shape}")
    out_f, in_f = w.shape
    pad = (GROUP - (in_f % GROUP)) % GROUP
    if pad:
        w = np.pad(w, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
        in_f += pad
    if not np.isfinite(w).all():
        raise ValueError("Q1_0 weight contains NaN or Inf")

    groups = in_f // GROUP
    bits = (w >= 0.0).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little").reshape(out_f, groups, 16)
    scales = np.abs(w).reshape(out_f, groups, GROUP).mean(axis=-1).astype("<f2")
    blocks = np.empty((out_f, groups, 18), dtype=np.uint8)
    blocks[:, :, 0:2] = scales.view(np.uint8).reshape(out_f, groups, 2)
    blocks[:, :, 2:] = packed
    return [in_f, out_f], blocks.tobytes()


def pack_f32(tensor: np.ndarray):
    arr = np.ascontiguousarray(np.asarray(tensor, dtype="<f4").reshape(-1))
    if not np.isfinite(arr).all():
        raise ValueError("F32 tensor contains NaN or Inf")
    return [arr.size], arr.tobytes()


def export_mae_gguf(
    state_dict: Dict[str, torch.Tensor],
    cfg: MAEConfig,
    out_path: Path,
    name: str = "q1-mae",
) -> None:
    cfg.validate()
    if cfg.enc_dim % GROUP != 0 or cfg.enc_ffn_dim % GROUP != 0:
        raise ValueError("enc_dim and enc_ffn_dim must be multiples of 128")
    if cfg.dec_dim % GROUP != 0 or cfg.dec_ffn_dim % GROUP != 0:
        raise ValueError("dec_dim and dec_ffn_dim must be multiples of 128")
    if cfg.pred_hidden_dim > 0 and cfg.pred_hidden_dim % GROUP != 0:
        raise ValueError("pred_hidden_dim must be a multiple of 128 when enabled")

    writer = GGUFWriter()
    writer.add_string("general.architecture", "mae")
    writer.add_string("general.type", "model")
    writer.add_string("general.name", name)
    writer.add_u32("general.quantization_version", 2)
    writer.add_u32("general.file_type", 40)  # MOSTLY_Q1_0
    writer.add_u32("general.alignment", ALIGNMENT)

    writer.add_u32("mae.img_size", cfg.img_size)
    writer.add_u32("mae.patch_size", cfg.patch_size)
    writer.add_u32("mae.in_chans", cfg.in_chans)
    writer.add_u32("mae.enc_dim", cfg.enc_dim)
    writer.add_u32("mae.enc_layers", cfg.enc_layers)
    writer.add_u32("mae.enc_heads", cfg.enc_heads)
    writer.add_u32("mae.enc_ffn_dim", cfg.enc_ffn_dim)
    writer.add_u32("mae.dec_dim", cfg.dec_dim)
    writer.add_u32("mae.dec_layers", cfg.dec_layers)
    writer.add_u32("mae.dec_heads", cfg.dec_heads)
    writer.add_u32("mae.dec_ffn_dim", cfg.dec_ffn_dim)
    writer.add_u32("mae.pred_hidden_dim", cfg.pred_hidden_dim)
    writer.add_bool("mae.qk_norm", cfg.qk_norm)
    writer.add_f32("mae.layer_norm_eps", cfg.layer_norm_eps)
    writer.add_f32("mae.default_mask_ratio", cfg.mask_ratio)

    def get_np(key: str) -> np.ndarray:
        if key not in state_dict:
            raise KeyError(f"Missing tensor in checkpoint: {key}")
        return state_dict[key].detach().float().cpu().numpy()

    def add_q1(gguf_name: str, pt_key: str) -> None:
        dims, payload = pack_q1_0(get_np(pt_key))
        writer.add_tensor(gguf_name, dims, TENSOR_Q1_0, payload)

    def add_f32(gguf_name: str, pt_key: str) -> None:
        dims, payload = pack_f32(get_np(pt_key))
        writer.add_tensor(gguf_name, dims, TENSOR_F32, payload)

    def add_linear(gguf_prefix: str, pt_prefix: str) -> None:
        add_q1(f"{gguf_prefix}.weight", f"{pt_prefix}.weight")
        add_f32(f"{gguf_prefix}.bias", f"{pt_prefix}.bias")

    def add_ln(gguf_prefix: str, pt_prefix: str) -> None:
        add_f32(f"{gguf_prefix}.weight", f"{pt_prefix}.weight")
        add_f32(f"{gguf_prefix}.bias", f"{pt_prefix}.bias")

    def add_blocks(gguf_role: str, pt_role: str, count: int) -> None:
        for i in range(count):
            gp = f"{gguf_role}.blk.{i}"
            pp = f"{pt_role}.{i}"
            add_ln(f"{gp}.norm1", f"{pp}.norm1")
            add_linear(f"{gp}.attn_qkv", f"{pp}.attn.wqkv")
            if cfg.qk_norm:
                add_ln(f"{gp}.attn_q_norm", f"{pp}.attn.q_norm")
                add_ln(f"{gp}.attn_k_norm", f"{pp}.attn.k_norm")
            add_linear(f"{gp}.attn_out", f"{pp}.attn.wo")
            add_ln(f"{gp}.norm2", f"{pp}.norm2")
            add_linear(f"{gp}.ffn_up", f"{pp}.fc1")
            add_linear(f"{gp}.ffn_down", f"{pp}.fc2")

    # Encoder
    add_linear("patch_embed", "patch_embed")
    add_blocks("enc", "enc_blocks", cfg.enc_layers)
    add_ln("enc_norm", "enc_norm")

    # Decoder
    add_linear("decoder_embed", "decoder_embed")
    add_f32("mask_token", "mask_token")
    add_blocks("dec", "dec_blocks", cfg.dec_layers)
    add_ln("dec_norm", "dec_norm")

    if cfg.pred_hidden_dim > 0:
        add_linear("pred_hidden.fc", "pred_hidden.0")
        add_ln("pred_hidden.norm", "pred_hidden.2")

    add_linear("decoder_pred", "decoder_pred")

    writer.write(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Q1MAE PyTorch checkpoint to Q1_0 GGUF")
    parser.add_argument("checkpoint", type=Path, help="Path to best.pt / latest.pt")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    parser.add_argument("--name", type=str, default=None, help="general.name metadata")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "config" in ckpt:
        cfg_dict = ckpt["config"]
    else:
        cfg_path = args.checkpoint.parent / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Checkpoint has no 'config' and {cfg_path} not found")
        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))

    valid_fields = {f.name for f in MAEConfig.__dataclass_fields__.values()}
    cfg = MAEConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    sd = ckpt["model"] if "model" in ckpt else ckpt
    name = args.name or args.checkpoint.parent.name

    export_mae_gguf(sd, cfg, args.output, name=name)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Exported {args.output} ({size_mb:.2f} MiB, arch=mae, img={cfg.img_size}, patch={cfg.patch_size})")


if __name__ == "__main__":
    main()
