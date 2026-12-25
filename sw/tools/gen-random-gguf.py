#!/usr/bin/env python3
"""
gen-random-gguf.py —— 基于模型结构声明 (gguf_spec.py) 生成随机合法 GGUF v3 文件。

设计定位：
1. 本工具不实现任何合法性校验逻辑（合法性单一事实来源始终是 C 侧 q1-infer --check）；
2. 读取各模型目录下的声明文件（如 sw/model/qwen3/gguf_spec.py、sw/model/mae/gguf_spec.py），
   既可通过 --describe 打印面向训练侧的结构说明，也可按声明写出数值安全的随机合法 GGUF v3；
3. 零第三方依赖（仅 Python 标准库），支持全栈可执行的 7 种权重格式：
   F32 / F16 / BF16 / Q8_0 / Q4_0 / MXFP4 / Q1_0。
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# 与 sw/util/q1-gguf.c 严格一致的 GGUF v3 元数据值类型编号
GGUF_VAL_TYPES: Dict[str, int] = {
    "u8": 0,
    "i8": 1,
    "u16": 2,
    "i16": 3,
    "u32": 4,
    "i32": 5,
    "f32": 6,
    "bool": 7,
    "str": 8,
    "array": 9,
    "u64": 10,
    "i64": 11,
    "f64": 12,
}

# 与 sw/util/q1-format.c 严格一致的张量格式表：(type_id, group_size, block_bytes, is_quant)
FORMAT_TABLE: Dict[str, Tuple[int, int, int, bool]] = {
    "F32":   (0,   1,   4,  False),
    "F16":   (1,   1,   2,  False),
    "Q4_0":  (2,   32,  18, True),
    "Q8_0":  (8,   32,  34, True),
    "BF16":  (30,  1,   2,  False),
    "MXFP4": (39,  32,  17, True),
    "Q1_0":  (41,  128, 18, True),
}


def align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def encode_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def encode_scalar(val_type: str, val: Any) -> bytes:
    if val_type == "u8":
        return struct.pack("<B", int(val))
    if val_type == "i8":
        return struct.pack("<b", int(val))
    if val_type == "u16":
        return struct.pack("<H", int(val))
    if val_type == "i16":
        return struct.pack("<h", int(val))
    if val_type == "u32":
        return struct.pack("<I", int(val))
    if val_type == "i32":
        return struct.pack("<i", int(val))
    if val_type == "u64":
        return struct.pack("<Q", int(val))
    if val_type == "i64":
        return struct.pack("<q", int(val))
    if val_type == "f32":
        return struct.pack("<f", float(val))
    if val_type == "f64":
        return struct.pack("<d", float(val))
    if val_type == "bool":
        return struct.pack("<B", 1 if bool(val) else 0)
    if val_type == "str":
        return encode_string(str(val))
    raise ValueError(f"Unsupported GGUF scalar type: {val_type}")


def encode_kv(key: str, val_type: str, val: Any) -> bytes:
    out = bytearray(encode_string(key))
    if val_type.startswith("array[") and val_type.endswith("]"):
        elem_type = val_type[6:-1]
        if elem_type not in GGUF_VAL_TYPES or elem_type == "array":
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        items = list(val)
        out += struct.pack("<IIQ", GGUF_VAL_TYPES["array"], GGUF_VAL_TYPES[elem_type], len(items))
        for item in items:
            out += encode_scalar(elem_type, item)
        return bytes(out)

    if val_type not in GGUF_VAL_TYPES or val_type == "array":
        raise ValueError(f"Unsupported GGUF metadata type: {val_type}")
    out += struct.pack("<I", GGUF_VAL_TYPES[val_type])
    out += encode_scalar(val_type, val)
    return bytes(out)


def _float_to_bf16_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def _sample_init_value(rng: random.Random, init: str) -> float:
    if init == "norm_w":
        return 1.0 + rng.uniform(-0.02, 0.02)
    if init == "zero":
        return 0.0
    return rng.uniform(-0.04, 0.04)


def make_random_tensor_bytes(
    dims: List[int],
    fmt: str,
    rng: random.Random,
    init: str = "rand",
) -> Tuple[int, bytes]:
    """生成符合指定 GGUF 格式的数值安全随机张量字节（避免 NaN/Inf scale）。"""
    fmt_key = fmt.upper()
    if fmt_key not in FORMAT_TABLE:
        raise ValueError(f"Unsupported tensor format '{fmt}'. Supported: {', '.join(FORMAT_TABLE)}")

    type_id, group_size, block_bytes, is_quant = FORMAT_TABLE[fmt_key]
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"Invalid tensor dims: {dims}")

    cols = int(dims[0])
    rows = 1
    for d in dims[1:]:
        rows *= int(d)

    if cols % group_size != 0:
        raise ValueError(
            f"dims[0]={cols} must be divisible by group_size={group_size} for format {fmt_key}"
        )

    groups_per_row = cols // group_size
    total_blocks = rows * groups_per_row

    if not is_quant:
        total_elems = rows * cols
        if init == "zero":
            return type_id, bytes(total_elems * block_bytes)

        # 用小周期随机池加速大张量生成，同时保持数值分布有限且无 NaN/Inf
        pool_len = min(total_elems, 4096)
        if fmt_key == "F32":
            vals = [_sample_init_value(rng, init) for _ in range(pool_len)]
            chunk = struct.pack(f"<{pool_len}f", *vals)
        elif fmt_key == "F16":
            vals = [_sample_init_value(rng, init) for _ in range(pool_len)]
            chunk = struct.pack(f"<{pool_len}e", *vals)
        elif fmt_key == "BF16":
            vals = [_float_to_bf16_u16(_sample_init_value(rng, init)) for _ in range(pool_len)]
            chunk = struct.pack(f"<{pool_len}H", *vals)
        else:
            raise AssertionError(f"Unhandled float format: {fmt_key}")

        repeats, rem = divmod(total_elems, pool_len)
        buf = bytearray(chunk * repeats)
        if rem:
            buf += chunk[: rem * block_bytes]
        return type_id, bytes(buf)

    # 分组量化块：scale 保持有限小正数，载荷随机字节（避免 NaN/Inf 并使前向推理稳定）
    pool_blocks = min(total_blocks, 2048)
    pool = bytearray()
    if fmt_key == "Q1_0":
        for _ in range(pool_blocks):
            pool += struct.pack("<e", rng.uniform(0.015, 0.045))
            pool += rng.randbytes(16)
    elif fmt_key == "Q4_0":
        for _ in range(pool_blocks):
            pool += struct.pack("<e", rng.uniform(0.005, 0.02))
            pool += rng.randbytes(16)
    elif fmt_key == "Q8_0":
        for _ in range(pool_blocks):
            pool += struct.pack("<e", rng.uniform(0.0005, 0.002))
            pool += rng.randbytes(32)
    elif fmt_key == "MXFP4":
        for _ in range(pool_blocks):
            # E8M0: exp byte 121..125 -> scale in [2^-6, 2^-2]
            pool.append(rng.randint(121, 125))
            pool += rng.randbytes(16)
    else:
        raise AssertionError(f"Unhandled quant format: {fmt_key}")

    repeats, rem = divmod(total_blocks, pool_blocks)
    buf = bytearray(pool * repeats)
    if rem:
        buf += pool[: rem * block_bytes]
    return type_id, bytes(buf)


def load_spec_module(spec_path: Path):
    spec_path = spec_path.resolve()
    if not spec_path.is_file():
        raise FileNotFoundError(f"Spec file not found: {spec_path}")
    mod_spec = importlib.util.spec_from_file_location("q1_model_gguf_spec", str(spec_path))
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError(f"Failed loading spec module from {spec_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    if not hasattr(mod, "build_spec") or not hasattr(mod, "DEFAULT_CONFIG"):
        raise RuntimeError(f"Spec module '{spec_path}' must define DEFAULT_CONFIG and build_spec(cfg)")
    return mod


def parse_override_value(raw: str, template: Any) -> Any:
    if isinstance(template, bool):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean value: {raw!r}")
    if isinstance(template, int):
        return int(raw, 0)
    if isinstance(template, float):
        return float(raw)
    return raw


def apply_overrides(default_cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    cfg = dict(default_cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set entry (expected KEY=VAL): {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in cfg:
            raise KeyError(f"Unknown config key '{k}'. Valid keys: {', '.join(cfg.keys())}")
        cfg[k] = parse_override_value(v, cfg[k])
    return cfg


def write_gguf_from_spec(spec: Dict[str, Any], out_path: Path, seed: int = 42) -> Tuple[int, int]:
    alignment = int(spec.get("alignment", 32))
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"Invalid GGUF alignment: {alignment}")

    metadata = spec["metadata"]
    tensors = spec["tensors"]
    rng = random.Random(seed)

    # 1. 编码所有 KV 元数据
    kv_blob = bytearray()
    for entry in metadata:
        kv_blob += encode_kv(entry["key"], entry["type"], entry["value"])

    # 2. 生成随机张量载荷并计算相对偏移
    tensor_infos = bytearray()
    tensor_payloads: List[bytes] = []
    rel_offset = 0
    for t in tensors:
        name = str(t["name"])
        dims = [int(d) for d in t["dims"]]
        fmt = str(t["fmt"])
        init = str(t.get("init", "rand"))
        type_id, payload = make_random_tensor_bytes(dims, fmt, rng, init=init)

        rel_offset = align_up(rel_offset, alignment)
        tensor_infos += encode_string(name)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<IQ", type_id, rel_offset)

        tensor_payloads.append(payload)
        rel_offset += len(payload)

    # 3. 拼装 GGUF v3 头部 + 对齐填充 + 张量数据区
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata))
    header += kv_blob
    header += tensor_infos

    data_offset = align_up(len(header), alignment)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        if data_offset > len(header):
            f.write(bytes(data_offset - len(header)))
        cur = 0
        for payload in tensor_payloads:
            aligned_cur = align_up(cur, alignment)
            if aligned_cur > cur:
                f.write(bytes(aligned_cur - cur))
                cur = aligned_cur
            f.write(payload)
            cur += len(payload)
        total_bytes = f.tell()

    return len(tensors), total_bytes


def print_description(mod, cfg: Dict[str, Any], spec: Dict[str, Any]) -> None:
    arch = spec.get("arch", getattr(mod, "ARCH", "unknown"))
    ver = spec.get("spec_version", getattr(mod, "SPEC_VERSION", "unknown"))
    desc = getattr(mod, "DESCRIPTION", "").strip()
    print(f"=== Q1-NPU GGUF Model Spec: {arch} ({ver}) ===")
    if desc:
        print(desc)
    print("\n[Config]")
    for k, v in cfg.items():
        print(f"  {k:<22} = {v!r}")

    print(f"\n[Metadata KV ({len(spec['metadata'])} keys)]")
    for entry in spec["metadata"]:
        req = "required" if entry.get("required", True) else "optional"
        val = entry["value"]
        if isinstance(val, list):
            val_preview = f"len={len(val)}"
        else:
            val_preview = repr(val)
        doc = entry.get("doc", "")
        print(f"  {entry['key']:<44} {entry['type']:<11} ({req})  ex={val_preview}"
              + (f"  # {doc}" if doc else ""))

    print(f"\n[Tensors ({len(spec['tensors'])} tensors, GGUF dims[0]=fastest/in_features)]")
    for t in spec["tensors"]:
        dims_str = "[" + ", ".join(str(d) for d in t["dims"]) + "]"
        doc = t.get("doc", "")
        print(f"  {t['name']:<38} {t['fmt']:<6} {dims_str:<14}"
              + (f"  # {doc}" if doc else ""))


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a random valid GGUF v3 file (or print schema description) from a model gguf_spec.py."
    )
    ap.add_argument("spec", type=Path, help="Path to model gguf_spec.py (e.g. sw/model/qwen3/gguf_spec.py)")
    ap.add_argument("-o", "--output", type=Path, help="Output .gguf file path")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for random weights (default: 42)")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Override a DEFAULT_CONFIG parameter (repeatable)",
    )
    ap.add_argument(
        "--describe",
        action="store_true",
        help="Print human-readable metadata and tensor structure specification",
    )
    args = ap.parse_args(argv)

    mod = load_spec_module(args.spec)
    cfg = apply_overrides(mod.DEFAULT_CONFIG, args.overrides)
    spec = mod.build_spec(cfg)

    if args.describe:
        print_description(mod, cfg, spec)
        if not args.output:
            return 0

    if not args.output:
        ap.error("either --output FILE or --describe is required")

    n_tensors, total_bytes = write_gguf_from_spec(spec, args.output, seed=args.seed)
    print(
        f"[OK] Generated random GGUF: {args.output} "
        f"(arch={spec.get('arch', '?')}, tensors={n_tensors}, size={total_bytes / 1024.0:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
