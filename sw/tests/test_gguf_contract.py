#!/usr/bin/env python3
"""
test_gguf_contract.py —— 端到端闭环测试：
  Python 结构声明 (gguf_spec.py) -> gen-random-gguf.py -> C 侧 q1-infer / q1-infer-soft --check

验证目标：
1. 各模型 gguf_spec.py 声明的结构与 C 侧真实加载器严格一致（消除文档腐烂与双源漂移）；
2. 动态插件版 q1-infer 与静态单文件纯 CPU 版 q1-infer-soft 均能通过 --check 并完成端到端 CPU 推理；
3. 对损坏/缺键/错形状/未知架构的非法 GGUF，C 校验器能稳定拒绝并返回非零退出码。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

SW_DIR = Path(__file__).resolve().parent.parent
GEN_SCRIPT = SW_DIR / "tools" / "gen-random-gguf.py"
Q1_INFER = SW_DIR / "q1-infer"
Q1_INFER_SOFT = SW_DIR / "q1-infer-soft"
QWEN3_SO = SW_DIR / "build" / "models" / "q1_qwen3_soft.so"
MAE_SO = SW_DIR / "build" / "models" / "q1_mae_soft.so"
QWEN3_SPEC = SW_DIR / "model" / "qwen3" / "gguf_spec.py"
MAE_SPEC = SW_DIR / "model" / "mae" / "gguf_spec.py"


def run_cmd(cmd: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
        )
    if not expect_ok and res.returncode == 0:
        raise AssertionError(
            f"Command unexpectedly succeeded: {' '.join(cmd)}\n"
            f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
        )
    return res


def load_gen_module():
    spec = importlib.util.spec_from_file_location("gen_random_gguf", str(GEN_SCRIPT))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_tiny_ppm(path: Path, width: int, height: int) -> None:
    pixels = bytearray()
    for y in range(height):
        for x in range(width):
            pixels.extend([(x * 4) & 0xFF, (y * 4) & 0xFF, ((x + y) * 2) & 0xFF])
    with path.open("wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        f.write(pixels)


def test_list_and_describe() -> None:
    res = run_cmd([str(Q1_INFER_SOFT), "--list"])
    assert "qwen3_soft" in res.stdout and "mae_soft" in res.stdout, res.stdout

    for spec_path in (QWEN3_SPEC, MAE_SPEC):
        dres = run_cmd([sys.executable, str(GEN_SCRIPT), str(spec_path), "--describe"])
        assert "[Metadata KV" in dres.stdout and "[Tensors" in dres.stdout, dres.stdout
    print("[PASS] q1-infer-soft --list & gguf_spec --describe")


def test_qwen3_contract(tmp: Path) -> None:
    cases = [
        ("qwen3_q1_tied.gguf", []),
        ("qwen3_q4_untied.gguf", ["--set", "weight_fmt=Q4_0", "--set", "emb_fmt=F16",
                                  "--set", "norm_fmt=F16", "--set", "tied_embeddings=false"]),
        ("qwen3_mxfp4.gguf", ["--set", "weight_fmt=MXFP4", "--set", "emb_fmt=Q8_0",
                              "--set", "n_layers=1"]),
    ]
    for fname, overrides in cases:
        out_gguf = tmp / fname
        run_cmd([sys.executable, str(GEN_SCRIPT), str(QWEN3_SPEC), "-o", str(out_gguf), *overrides])
        r1 = run_cmd([str(Q1_INFER), str(QWEN3_SO), str(out_gguf), "--check"])
        assert "[PASS]" in r1.stdout, r1.stdout
        r2 = run_cmd([str(Q1_INFER_SOFT), str(out_gguf), "--check"])
        assert "[PASS]" in r2.stdout and "qwen3_soft" in r2.stdout, r2.stdout
        r3 = run_cmd([str(Q1_INFER_SOFT), "qwen3", str(out_gguf), "--check"])
        assert "[PASS]" in r3.stdout, r3.stdout

    # 端到端短推理冒烟（确认生成的随机权重可直接跑通 CPU 推理不崩溃）
    run_cmd([str(Q1_INFER_SOFT), str(tmp / "qwen3_q1_tied.gguf"), "--prompt", "hello", "--steps", "2"])
    print("[PASS] qwen3 GGUF contract & CPU smoke inference")


def test_mae_contract(tmp: Path) -> None:
    cases = [
        ("mae_default.gguf", []),
        ("mae_q1_padded_noqk.gguf", ["--set", "patch_embed_fmt=Q1_0", "--set", "qk_norm=false",
                                     "--set", "pred_hidden_dim=0"]),
        ("mae_q4_bf16.gguf", ["--set", "weight_fmt=Q4_0", "--set", "norm_fmt=BF16",
                              "--set", "pred_fmt=F32"]),
    ]
    for fname, overrides in cases:
        out_gguf = tmp / fname
        run_cmd([sys.executable, str(GEN_SCRIPT), str(MAE_SPEC), "-o", str(out_gguf), *overrides])
        r1 = run_cmd([str(Q1_INFER), str(MAE_SO), str(out_gguf), "--check"])
        assert "[PASS]" in r1.stdout, r1.stdout
        r2 = run_cmd([str(Q1_INFER_SOFT), str(out_gguf), "--check"])
        assert "[PASS]" in r2.stdout and "mae_soft" in r2.stdout, r2.stdout

    # 端到端图像重建冒烟
    in_ppm = tmp / "in_64.ppm"
    out_png = tmp / "out_64.png"
    write_tiny_ppm(in_ppm, 64, 64)
    run_cmd([str(Q1_INFER_SOFT), str(tmp / "mae_default.gguf"),
             "--input", str(in_ppm), "--output", str(out_png), "--mask-ratio", "0.5"])
    assert out_png.is_file() and out_png.stat().st_size > 0
    print("[PASS] mae GGUF contract & CPU smoke inference")


def test_negative_cases(tmp: Path) -> None:
    gen = load_gen_module()
    q_mod = gen.load_spec_module(QWEN3_SPEC)

    # 1. 截断文件
    valid_path = tmp / "qwen3_q1_tied.gguf"
    raw = valid_path.read_bytes()
    trunc_path = tmp / "bad_truncated.gguf"
    trunc_path.write_bytes(raw[: len(raw) // 2])
    run_cmd([str(Q1_INFER_SOFT), str(trunc_path), "--check"], expect_ok=False)

    # 2. 非法魔数
    bad_magic = tmp / "bad_magic.gguf"
    bad_magic.write_bytes(b"BADF" + raw[4:])
    run_cmd([str(Q1_INFER_SOFT), str(bad_magic), "--check"], expect_ok=False)

    # 3. 缺失必填元数据键 (qwen3.block_count)
    spec_missing_kv = q_mod.build_spec(dict(q_mod.DEFAULT_CONFIG))
    spec_missing_kv["metadata"] = [
        m for m in spec_missing_kv["metadata"] if m["key"] != "qwen3.block_count"
    ]
    missing_kv_path = tmp / "bad_missing_kv.gguf"
    gen.write_gguf_from_spec(spec_missing_kv, missing_kv_path, seed=1)
    run_cmd([str(Q1_INFER_SOFT), str(missing_kv_path), "--check"], expect_ok=False)

    # 4. 未知架构
    spec_bad_arch = q_mod.build_spec(dict(q_mod.DEFAULT_CONFIG))
    for m in spec_bad_arch["metadata"]:
        if m["key"] == "general.architecture":
            m["value"] = "unknown_arch"
    bad_arch_path = tmp / "bad_arch.gguf"
    gen.write_gguf_from_spec(spec_bad_arch, bad_arch_path, seed=1)
    run_cmd([str(Q1_INFER_SOFT), str(bad_arch_path), "--check"], expect_ok=False)

    # 5. 张量形状错误 (blk.0.attn_q.weight 输出维度不匹配)
    spec_bad_shape = q_mod.build_spec(dict(q_mod.DEFAULT_CONFIG))
    for t in spec_bad_shape["tensors"]:
        if t["name"] == "blk.0.attn_q.weight":
            t["dims"] = [128, 64]
    bad_shape_path = tmp / "bad_shape.gguf"
    gen.write_gguf_from_spec(spec_bad_shape, bad_shape_path, seed=1)
    run_cmd([str(Q1_INFER_SOFT), str(bad_shape_path), "--check"], expect_ok=False)

    print("[PASS] negative GGUF rejection cases (5/5)")


def main() -> int:
    for p in (Q1_INFER, Q1_INFER_SOFT, QWEN3_SO, MAE_SO):
        if not p.is_file():
            raise FileNotFoundError(f"Required build artifact missing: {p}")

    with tempfile.TemporaryDirectory(prefix="q1_gguf_contract_") as td:
        tmp = Path(td)
        test_list_and_describe()
        test_qwen3_contract(tmp)
        test_mae_contract(tmp)
        test_negative_cases(tmp)

    print("ALL GGUF CONTRACT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
