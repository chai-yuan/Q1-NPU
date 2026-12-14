#!/usr/bin/env python3
"""End-to-end functional smoke tests for Q1-NPU v3 (HW=v3) via simple_test."""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Bit-level format helpers (BF16 / FP16 / Q1_0 / Q8_G128)
# ---------------------------------------------------------------------------
def float_to_bf16_bits(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u32 & 0x7F80_0000) == 0:
        return 0
    if (u32 & 0x7F80_0000) == 0x7F80_0000:
        return ((u32 >> 16) & 0x8000) | 0x7F7F
    rounded = (u32 & 0x7FFF_FFFF) + 0x7FFF + ((u32 >> 16) & 1)
    if (rounded & 0x7F80_0000) == 0x7F80_0000:
        return ((u32 >> 16) & 0x8000) | 0x7F7F
    return ((u32 >> 16) & 0x8000) | ((rounded >> 16) & 0x7FFF)


def bf16_bits_to_float(bits: int) -> float:
    if (bits & 0x7F80) == 0:
        return 0.0
    u32 = (bits & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def float_to_fp16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def fp16_bits_to_float(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def align_up(x: int, align: int) -> int:
    return (x + align - 1) // align * align


# ---------------------------------------------------------------------------
# Q1-NPU v3 128-bit ISA encoders
# ---------------------------------------------------------------------------
def pack_dep(pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    return ((pop_prev & 1) << 4) | ((pop_next & 1) << 5) | ((push_prev & 1) << 6) | ((push_next & 1) << 7)


def enc_load(
    dst_target: int,
    dst_bank: int,
    src_fmt: int,
    sram_slot: int,
    count_outer: int,
    count_inner: int,
    dram_addr: int,
    dram_stride: int = 0,
    act_k_stride: int = 0,
    pop_prev: int = 0,
    pop_next: int = 0,
    push_prev: int = 0,
    push_next: int = 0,
) -> int:
    lo = (
        0x1
        | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((dst_target & 0x7) << 8)
        | ((dst_bank & 0x1) << 11)
        | ((src_fmt & 0x3) << 12)
        | ((sram_slot & 0xFF) << 16)
        | ((count_outer & 0xFF) << 24)
        | ((count_inner & 0xFFFF) << 32)
        | ((act_k_stride & 0xFF) << 48)
    )
    hi = (dram_addr & 0xFFFF_FFFF) | ((dram_stride & 0xFFFF_FFFF) << 32)
    return (hi << 64) | lo


def enc_gemm(
    act_bank: int,
    wgt_bank: int,
    acc_bank: int,
    accum_en: int,
    k_groups: int,
    rows_m: int,
    cols_n: int,
    act_slot_base: int,
    act_k_stride: int,
    wgt_slot_base: int,
    pop_prev: int = 0,
    pop_next: int = 0,
    push_prev: int = 0,
    push_next: int = 0,
) -> int:
    lo = (
        0x2
        | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((act_bank & 0x1) << 8)
        | ((wgt_bank & 0x1) << 9)
        | ((acc_bank & 0x1) << 10)
        | ((accum_en & 0x1) << 11)
        | ((k_groups & 0xF) << 12)
        | ((rows_m & 0xFF) << 16)
        | ((cols_n & 0xFF) << 24)
        | ((act_slot_base & 0xFF) << 32)
        | ((act_k_stride & 0xFF) << 40)
        | ((wgt_slot_base & 0x3) << 48)
    )
    return lo


def enc_store(
    acc_bank: int,
    aux_bank: int,
    rows_m: int,
    cols_n: int,
    dram_dst_addr: int,
    dram_dst_stride: int = 0,
    scale_en: int = 0,
    bias_en: int = 0,
    act_mode: int = 0,
    fuse_mode: int = 0,
    out_fmt: int = 0,
    pop_prev: int = 0,
    pop_next: int = 0,
    push_prev: int = 0,
    push_next: int = 0,
) -> int:
    lo = (
        0x3
        | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((acc_bank & 0x1) << 8)
        | ((aux_bank & 0x1) << 9)
        | ((scale_en & 0x1) << 10)
        | ((bias_en & 0x1) << 11)
        | ((act_mode & 0x3) << 12)
        | ((fuse_mode & 0x3) << 14)
        | ((out_fmt & 0x1) << 16)
        | ((rows_m & 0xFF) << 24)
        | ((cols_n & 0xFFFF) << 32)
    )
    hi = (dram_dst_addr & 0xFFFF_FFFF) | ((dram_dst_stride & 0xFFFF_FFFF) << 32)
    return (hi << 64) | lo


def enc_sync(
    target_q: int,
    pop_prev: int = 0,
    pop_next: int = 0,
    push_prev: int = 0,
    push_next: int = 0,
) -> int:
    return 0x4 | pack_dep(pop_prev, pop_next, push_prev, push_next) | ((target_q & 0x3) << 8)


def enc_finish(pop_prev: int = 0) -> int:
    return 0xF | ((pop_prev & 1) << 4)


# ---------------------------------------------------------------------------
# Tensor packing helpers
# ---------------------------------------------------------------------------
def pack_q1_0_tile(weights_sign: list[list[int]], scales: list[float]) -> bytes:
    """Pack N channels x 128 binary weights (+1/-1) + FP16 scale into 18B/ch."""
    buf = bytearray()
    for ch, (bits_row, sc) in enumerate(zip(weights_sign, scales)):
        assert len(bits_row) == 128
        sc_u16 = float_to_fp16_bits(sc)
        buf.extend(struct.pack("<H", sc_u16))
        for b in range(16):
            byte_val = 0
            for bit in range(8):
                if bits_row[b * 8 + bit] > 0:
                    byte_val |= 1 << bit
            buf.append(byte_val)
    pad = align_up(len(buf), 8) - len(buf)
    buf.extend(b"\x00" * pad)
    return bytes(buf)


EXTRA_SIM_ARGS: list[str] = []


def run_sim(sim_bin: Path, insns: list[int], mem: bytearray) -> bytes:
    with tempfile.TemporaryDirectory(prefix="q1v3_test_") as td:
        td_path = Path(td)
        cmd_path = td_path / "commands.hex"
        mem_path = td_path / "memory.img"
        out_path = td_path / "memory_out.img"

        with open(cmd_path, "w") as f:
            for insn in insns:
                f.write(f"{insn:032x}\n")
        mem_path.write_bytes(mem)

        proc = subprocess.run(
            [str(sim_bin), str(cmd_path), str(mem_path), *EXTRA_SIM_ARGS],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"sim failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        for line in proc.stdout.strip().splitlines():
            if line.startswith("finished (") or line.startswith("bnn_sim_data_memory:") or line.startswith("  "):
                print("  ", line)
        return out_path.read_bytes()


def check_bf16_matrix(
    name: str,
    out_bytes: bytes,
    dst_addr: int,
    rows: int,
    cols: int,
    expected: list[list[float]],
    rtol: float = 0.03,
    atol: float = 0.05,
) -> None:
    stride = align_up(cols * 2, 8)
    max_err = 0.0
    for r in range(rows):
        for c in range(cols):
            off = dst_addr + r * stride + c * 2
            got_bits = struct.unpack_from("<H", out_bytes, off)[0]
            got = bf16_bits_to_float(got_bits)
            exp = expected[r][c]
            err = abs(got - exp)
            max_err = max(max_err, err)
            tol = atol + rtol * abs(exp)
            if err > tol:
                raise AssertionError(
                    f"[{name}] mismatch at ({r},{c}): got={got} (0x{got_bits:04x}), "
                    f"exp={exp}, err={err} > tol={tol}"
                )
    print(f"  PASS {name} (max_abs_err={max_err:.5f})")


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------
def test_case_1_int8_basic(sim_bin: Path) -> None:
    """M=1, N=8, K=128, INT8 passthrough -> Q1_0 GEMM -> BF16 Store."""
    M, N, K = 1, 8, 128
    mem = bytearray(65536)
    act_addr = 0x1000
    wgt_addr = 0x2000
    out_addr = 0x4000

    act = [[((k % 17) - 8) for k in range(K)] for _ in range(M)]
    for m in range(M):
        for k in range(K):
            mem[act_addr + m * K + k] = act[m][k] & 0xFF

    w_sign = [[1 if ((n + k) % 3 != 0) else -1 for k in range(K)] for n in range(N)]
    w_scale = [0.25 * (n + 1) for n in range(N)]
    w_bytes = pack_q1_0_tile(w_sign, w_scale)
    mem[wgt_addr : wgt_addr + len(w_bytes)] = w_bytes

    insns = [
        enc_load(dst_target=1, dst_bank=0, src_fmt=1, sram_slot=0, count_outer=M, count_inner=1,
                 dram_addr=act_addr, act_k_stride=1, push_next=0),
        enc_load(dst_target=0, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=wgt_addr, push_next=1),
        enc_gemm(act_bank=0, wgt_bank=0, acc_bank=0, accum_en=0, k_groups=1, rows_m=M, cols_n=N,
                 act_slot_base=0, act_k_stride=1, wgt_slot_base=0, pop_prev=1, push_next=1),
        enc_store(acc_bank=0, aux_bank=0, rows_m=M, cols_n=N, dram_dst_addr=out_addr, pop_prev=1),
        enc_finish(pop_prev=0),
    ]
    out_mem = run_sim(sim_bin, insns, mem)

    expected = [
        [sum(act[m][k] * w_sign[n][k] for k in range(K)) * fp16_bits_to_float(float_to_fp16_bits(w_scale[n]))
         for n in range(N)]
        for m in range(M)
    ]
    check_bf16_matrix("case1_int8_basic", out_mem, out_addr, M, N, expected)


def test_case_2_bf16_multik_scale_bias_relu(sim_bin: Path) -> None:
    """M=5, N=11, K=256 (k_groups=2), BF16 dyn quant -> GEMM -> Scale+Bias+ReLU + tail WSTRB."""
    M, N, K_GRPS = 5, 11, 2
    K = K_GRPS * 128
    mem = bytearray(131072)
    act_addr = 0x1000
    wgt_addr = 0x3000
    sc_addr  = 0x6000
    bi_addr  = 0x6100
    out_addr = 0x8000

    # Canary pattern in output region to verify tail WSTRB doesn't clobber padding bytes
    row_stride = align_up(N * 2, 8)
    for off in range(out_addr, out_addr + M * row_stride):
        mem[off] = 0xA5

    act_f = [[math.sin(0.13 * (m * 31 + k) + 0.2) * 2.5 for k in range(K)] for m in range(M)]
    for m in range(M):
        for k in range(K):
            b16 = float_to_bf16_bits(act_f[m][k])
            struct.pack_into("<H", mem, act_addr + (m * K + k) * 2, b16)

    w_sign = [[[1 if ((kt * 7 + n * 3 + k) % 5 < 3) else -1 for k in range(128)] for n in range(N)] for kt in range(K_GRPS)]
    w_scale = [[0.02 * (n + 1) * (kt + 1) for n in range(N)] for kt in range(K_GRPS)]
    tile_stride = align_up(N * 18, 8)
    for kt in range(K_GRPS):
        wb = pack_q1_0_tile(w_sign[kt], w_scale[kt])
        mem[wgt_addr + kt * tile_stride : wgt_addr + kt * tile_stride + len(wb)] = wb

    ch_scale = [0.5 + 0.1 * n for n in range(N)]
    ch_bias  = [-1.0 + 0.35 * n for n in range(N)]
    for n in range(N):
        struct.pack_into("<H", mem, sc_addr + n * 2, float_to_bf16_bits(ch_scale[n]))
        struct.pack_into("<H", mem, bi_addr + n * 2, float_to_bf16_bits(ch_bias[n]))

    insns = [
        # Load BF16 activations (M=5, k_groups=2, act_k_stride=M=5 -> [kt][m])
        enc_load(dst_target=1, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=M, count_inner=K_GRPS,
                 dram_addr=act_addr, act_k_stride=M, push_next=0),
        # Load WGT (k_tiles=2, N=11) -> notify Compute
        enc_load(dst_target=0, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=K_GRPS, count_inner=N,
                 dram_addr=wgt_addr, push_next=1),
        # Load Aux scale & bias -> notify Store via push_prev (L->S)
        enc_load(dst_target=3, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=sc_addr, push_prev=0),
        enc_load(dst_target=3, dst_bank=0, src_fmt=1, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=bi_addr, push_prev=1),
        # GEMM across 2 K-groups
        enc_gemm(act_bank=0, wgt_bank=0, acc_bank=0, accum_en=0, k_groups=K_GRPS, rows_m=M, cols_n=N,
                 act_slot_base=0, act_k_stride=M, wgt_slot_base=0, pop_prev=1, push_next=1),
        # Store waiting on Compute (pop_prev) AND Load Aux (pop_next)
        enc_store(acc_bank=0, aux_bank=0, rows_m=M, cols_n=N, dram_dst_addr=out_addr,
                  scale_en=1, bias_en=1, act_mode=1, fuse_mode=0, out_fmt=0,
                  pop_prev=1, pop_next=1),
        enc_finish(pop_prev=0),
    ]
    out_mem = run_sim(sim_bin, insns, mem)

    expected = []
    for m in range(M):
        row = []
        for n in range(N):
            acc = 0.0
            for kt in range(K_GRPS):
                sc_w = fp16_bits_to_float(float_to_fp16_bits(w_scale[kt][n]))
                dot = sum(
                    bf16_bits_to_float(float_to_bf16_bits(act_f[m][kt * 128 + k])) * w_sign[kt][n][k]
                    for k in range(128)
                )
                acc += dot * sc_w
            v = acc * bf16_bits_to_float(float_to_bf16_bits(ch_scale[n])) + bf16_bits_to_float(float_to_bf16_bits(ch_bias[n]))
            v = max(0.0, v)
            row.append(v)
        expected.append(row)

    check_bf16_matrix("case2_bf16_multik_scale_bias_relu", out_mem, out_addr, M, N, expected, rtol=0.05, atol=0.15)

    # Verify tail padding byte (channel 11 = bytes 22..23 of each 24B row) untouched!
    for m in range(M):
        tail_off = out_addr + m * row_stride + N * 2
        assert out_mem[tail_off] == 0xA5 and out_mem[tail_off + 1] == 0xA5, (
            f"tail WSTRB clobbered padding byte at row {m}!"
        )
    print("  PASS case2 tail WSTRB protection verified")


def test_case_3_pwl_silu_fuse_add(sim_bin: Path) -> None:
    """M=4, N=16, K=128, Q8_G128 input + PWL LUT (SiLU) + FUSE_ADD residual."""
    M, N, K = 4, 16, 128
    mem = bytearray(131072)
    act_addr = 0x1000
    wgt_addr = 0x2000
    pwl_addr = 0x4000
    aux_addr = 0x5000
    out_addr = 0x7000

    # Pack Q8_G128 input (136B/row: 8B header with low 16b BF16 scale + 128 INT8)
    act_sc = [0.05 * (m + 1) for m in range(M)]
    act_q  = [[((m * 13 + k * 5) % 41) - 20 for k in range(K)] for m in range(M)]
    for m in range(M):
        base = act_addr + m * 136
        struct.pack_into("<H", mem, base, float_to_bf16_bits(act_sc[m]))
        for k in range(K):
            mem[base + 8 + k] = act_q[m][k] & 0xFF

    w_sign = [[1 if ((n * 5 + k) % 4 < 2) else -1 for k in range(K)] for n in range(N)]
    w_scale = [0.04 * (n + 1) for n in range(N)]
    wb = pack_q1_0_tile(w_sign, w_scale)
    mem[wgt_addr : wgt_addr + len(wb)] = wb

    # Build 66-entry SiLU PWL LUT: entries 0..63 cover [-8, 8) step 0.25, 64=(0,0), 65=(1,0)
    def silu(x: float) -> float:
        return x / (1.0 + math.exp(-x))

    pwl_kb = []
    for i in range(64):
        x0 = -8.0 + 0.25 * i
        x1 = x0 + 0.25
        y0, y1 = silu(x0), silu(x1)
        k_val = (y1 - y0) / 0.25
        b_val = y0 - k_val * x0
        pwl_kb.append((k_val, b_val))
    pwl_kb.append((0.0, 0.0))  # 64: x < -8
    pwl_kb.append((1.0, 0.0))  # 65: x >= 8
    for idx, (kv, bv) in enumerate(pwl_kb):
        struct.pack_into("<HH", mem, pwl_addr + idx * 4, float_to_fp16_bits(kv), float_to_fp16_bits(bv))

    aux_mat = [[0.25 * (m + 1) - 0.1 * n for n in range(N)] for m in range(M)]
    aux_stride = align_up(N * 2, 8)
    for m in range(M):
        for n in range(N):
            struct.pack_into("<H", mem, aux_addr + m * aux_stride + n * 2, float_to_bf16_bits(aux_mat[m][n]))

    insns = [
        enc_load(dst_target=1, dst_bank=0, src_fmt=2, sram_slot=0, count_outer=M, count_inner=1,
                 dram_addr=act_addr, act_k_stride=M, push_next=0),
        enc_load(dst_target=0, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=wgt_addr, push_next=1),
        enc_load(dst_target=4, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=1, count_inner=66,
                 dram_addr=pwl_addr, push_prev=0),
        enc_load(dst_target=2, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=M, count_inner=N,
                 dram_addr=aux_addr, push_prev=1),
        enc_gemm(act_bank=0, wgt_bank=0, acc_bank=0, accum_en=0, k_groups=1, rows_m=M, cols_n=N,
                 act_slot_base=0, act_k_stride=M, wgt_slot_base=0, pop_prev=1, push_next=1),
        enc_store(acc_bank=0, aux_bank=0, rows_m=M, cols_n=N, dram_dst_addr=out_addr,
                  act_mode=2, fuse_mode=1, out_fmt=0, pop_prev=1, pop_next=1),
        enc_finish(pop_prev=0),
    ]
    out_mem = run_sim(sim_bin, insns, mem)

    expected_add = []
    expected_mul = []
    for m in range(M):
        row_add = []
        row_mul = []
        s_a = bf16_bits_to_float(float_to_bf16_bits(act_sc[m]))
        for n in range(N):
            s_w = fp16_bits_to_float(float_to_fp16_bits(w_scale[n]))
            x = sum(act_q[m][k] * w_sign[n][k] for k in range(K)) * s_w * s_a
            aux = bf16_bits_to_float(float_to_bf16_bits(aux_mat[m][n]))
            y = silu(x)
            row_add.append(y + aux)
            row_mul.append(y * aux)
        expected_add.append(row_add)
        expected_mul.append(row_mul)

    check_bf16_matrix("case3_pwl_silu_fuse_add", out_mem, out_addr, M, N,
                      expected_add, rtol=0.05, atol=0.1)

    insns_mul = list(insns)
    insns_mul[5] = enc_store(acc_bank=0, aux_bank=0, rows_m=M, cols_n=N,
                             dram_dst_addr=out_addr, act_mode=2, fuse_mode=2,
                             out_fmt=0, pop_prev=1, pop_next=1)
    out_mem_mul = run_sim(sim_bin, insns_mul, mem)
    check_bf16_matrix("case3_pwl_silu_fuse_mul", out_mem_mul, out_addr, M, N,
                      expected_mul, rtol=0.05, atol=0.1)


def test_case_4_q8_g128_output_and_pingpong(sim_bin: Path) -> None:
    """M=2, N=128, K=128, Q8_G128 output + Ping-Pong Bank 0/1 across 2 N-tiles."""
    M, N, K = 2, 128, 128
    mem = bytearray(131072)
    act_addr = 0x1000
    wgt0_addr = 0x2000
    wgt1_addr = 0x4000
    out0_addr = 0x8000
    out1_addr = 0x9000

    act = [[((m * 11 + k * 7) % 31) - 15 for k in range(K)] for m in range(M)]
    for m in range(M):
        for k in range(K):
            mem[act_addr + m * K + k] = act[m][k] & 0xFF

    w_sign_0 = [[1 if ((n * 3 + k) % 5 < 3) else -1 for k in range(K)] for n in range(N)]
    w_scale_0 = [0.01 * ((n % 16) + 1) for n in range(N)]
    w_sign_1 = [[1 if ((n * 7 + k) % 5 < 2) else -1 for k in range(K)] for n in range(N)]
    w_scale_1 = [0.015 * ((n % 12) + 1) for n in range(N)]

    wb0 = pack_q1_0_tile(w_sign_0, w_scale_0)
    wb1 = pack_q1_0_tile(w_sign_1, w_scale_1)
    mem[wgt0_addr : wgt0_addr + len(wb0)] = wb0
    mem[wgt1_addr : wgt1_addr + len(wb1)] = wb1

    insns = [
        # Load Act into Bank 0 + Wgt0 into Bank 0 -> notify Compute
        enc_load(dst_target=1, dst_bank=0, src_fmt=1, sram_slot=0, count_outer=M, count_inner=1,
                 dram_addr=act_addr, act_k_stride=M, push_next=0),
        enc_load(dst_target=0, dst_bank=0, src_fmt=0, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=wgt0_addr, push_next=1),
        # Compute Tile 0 -> Acc Bank 0 (and concurrently Load Wgt1 -> Wgt Bank 1!)
        enc_gemm(act_bank=0, wgt_bank=0, acc_bank=0, accum_en=0, k_groups=1, rows_m=M, cols_n=N,
                 act_slot_base=0, act_k_stride=M, wgt_slot_base=0, pop_prev=1, push_prev=1, push_next=1),
        enc_load(dst_target=0, dst_bank=1, src_fmt=0, sram_slot=0, count_outer=1, count_inner=N,
                 dram_addr=wgt1_addr, push_next=1),
        # Compute Tile 1 -> Acc Bank 1 while Store writes Tile 0 as Q8_G128!
        enc_gemm(act_bank=0, wgt_bank=1, acc_bank=1, accum_en=0, k_groups=1, rows_m=M, cols_n=N,
                 act_slot_base=0, act_k_stride=M, wgt_slot_base=0, pop_prev=1, push_next=1),
        enc_store(acc_bank=0, aux_bank=0, rows_m=M, cols_n=N, dram_dst_addr=out0_addr,
                  out_fmt=1, pop_prev=1, push_prev=1),
        enc_store(acc_bank=1, aux_bank=0, rows_m=M, cols_n=N, dram_dst_addr=out1_addr,
                  out_fmt=0, pop_prev=1),
        enc_finish(pop_prev=0),
    ]
    out_mem = run_sim(sim_bin, insns, mem)

    # Check Tile 0 (Q8_G128 dequantized vs float golden)
    max_err_q8 = 0.0
    for m in range(M):
        base = out0_addr + m * 136
        sc_bits = struct.unpack_from("<H", out_mem, base)[0]
        sc = bf16_bits_to_float(sc_bits)
        for n in range(N):
            q_val = struct.unpack_from("<b", out_mem, base + 8 + n)[0]
            got = q_val * sc
            exp = sum(act[m][k] * w_sign_0[n][k] for k in range(K)) * fp16_bits_to_float(float_to_fp16_bits(w_scale_0[n]))
            err = abs(got - exp)
            max_err_q8 = max(max_err_q8, err)
            assert err <= 0.15 + 0.05 * abs(exp), f"Q8_G128 mismatch at ({m},{n}): got={got}, exp={exp}"
    print(f"  PASS case4_tile0_q8_g128 (max_abs_err={max_err_q8:.5f})")

    # Check Tile 1 (BF16)
    expected_1 = [
        [sum(act[m][k] * w_sign_1[n][k] for k in range(K)) * fp16_bits_to_float(float_to_fp16_bits(w_scale_1[n]))
         for n in range(N)]
        for m in range(M)
    ]
    check_bf16_matrix("case4_tile1_pingpong_bf16", out_mem, out1_addr, M, N, expected_1)


def main() -> int:
    global EXTRA_SIM_ARGS
    EXTRA_SIM_ARGS = sys.argv[1:]
    sim_bin = Path(__file__).resolve().parent.parent / "build" / "Vbnn_sim_top"
    if not sim_bin.exists():
        print(f"ERROR: simulator binary not found at {sim_bin}", file=sys.stderr)
        return 1
    extra_desc = f" with args {EXTRA_SIM_ARGS}" if EXTRA_SIM_ARGS else ""
    print(f"Running Q1-NPU v3 end-to-end smoke suite against {sim_bin}{extra_desc}...")
    test_case_1_int8_basic(sim_bin)
    test_case_2_bf16_multik_scale_bias_relu(sim_bin)
    test_case_3_pwl_silu_fuse_add(sim_bin)
    test_case_4_q8_g128_output_and_pingpong(sim_bin)
    print("ALL Q1-NPU v3 SMOKE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
