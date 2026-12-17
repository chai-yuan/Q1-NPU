#!/usr/bin/env python3
"""End-to-end error handling & soft-reset DRAIN test suite for Q1-NPU v3.

Uses hw/sim/remote_sim (HW=v3) over real AXI4-Lite MMIO + AXI4 Full DMA to test:
  - DECODE_ERR -> DRAIN -> ERROR/ERR_CODE retention -> recovery
  - SEM_OVERFLOW_ERR -> DRAIN -> recovery
  - BUSY_LAUNCH_ERR -> non-fatal reject while active submission still finishes DONE
  - Mid-flight SOFT_RESET during active DMA traffic -> DRAIN -> clean recovery
"""

from __future__ import annotations

import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

MAGIC = 0x424E4E53
HEADER = struct.Struct("<IBBHII")

TYPE_READ_A = 0x02
TYPE_WRITE_A = 0x03
TYPE_QUIT = 0x04
TYPE_MMIO_WRITE = 0x10
TYPE_MMIO_READ = 0x11
TYPE_READ_R = 0x82
TYPE_WRITE_R = 0x83
TYPE_QUIT_ACK = 0x84
TYPE_MMIO_WRITE_RSP = 0x90
TYPE_MMIO_READ_RSP = 0x91

AXI_RESP_OKAY = 0x00
AXI_RESP_SLVERR = 0x02
AXI_RESP_DECERR = 0x03

REG_CTRL_STATUS = 0x00
REG_CYCLE_CNT = 0x04
REG_INSN_ADDR = 0x08
REG_INSN_COUNT = 0x0C
REG_DATA_BASE_LO = 0x10
REG_DATA_BASE_HI = 0x14
REG_INSN_RET_CNT = 0x18
REG_ERR_CODE = 0x1C
REG_CORE_ID = 0x20

CORE_MAGIC_V3 = 0x51315633
CTRL_LAUNCH = 1 << 0
CTRL_DONE = 1 << 1
CTRL_BUSY = 1 << 2
CTRL_ERROR = 1 << 3
CTRL_SOFT_RESET = 1 << 4

ERR_DECODE = 1 << 0
ERR_SEM_OVERFLOW = 1 << 1
ERR_AXI_RD = 1 << 2
ERR_AXI_WR = 1 << 3
ERR_BUSY_LAUNCH = 1 << 4


def recv_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise EOFError("connection closed by simulator")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket) -> dict:
    hdr = recv_exact(sock, HEADER.size)
    magic, mtype, flags, seq, addr, length = HEADER.unpack(hdr)
    assert magic == MAGIC, f"bad magic 0x{magic:08x}"
    payload = recv_exact(sock, length) if length else b""
    return {"type": mtype, "flags": flags, "seq": seq, "addr": addr, "payload": payload}


def send_msg(sock: socket.socket, mtype: int, seq: int = 0, addr: int = 0, flags: int = 0, payload: bytes = b"") -> None:
    sock.sendall(HEADER.pack(MAGIC, mtype, flags, seq, addr, len(payload)) + payload)


class RemoteSession:
    def __init__(self, server_bin: Path, mem_size: int = 256 * 1024, mmio_poll_cycles: int = 16) -> None:
        self.mem = bytearray(mem_size)
        self.seq = 1
        # Pick an ephemeral free loopback port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

        self.proc = subprocess.Popen(
            [str(server_bin), "--port", str(self.port), "--mmio-poll-cycles", str(mmio_poll_cycles)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.sock: socket.socket | None = None
        for _ in range(100):
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"remote_sim exited early ({self.proc.returncode}):\n{out}")
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                break
            except OSError:
                time.sleep(0.05)
        if self.sock is None:
            raise RuntimeError("failed to connect to remote_sim")

    def _service_mem(self, msg: dict) -> bool:
        t = msg["type"]
        addr = msg["addr"]
        if t == TYPE_READ_A:
            nbytes = struct.unpack("<I", msg["payload"])[0]
            if addr + nbytes > len(self.mem):
                poison = (b"\xEF\xBE\xAD\xDE" * ((nbytes + 3) // 4))[:nbytes]
                send_msg(self.sock, TYPE_READ_R, seq=msg["seq"], addr=addr, flags=AXI_RESP_DECERR, payload=poison)
                return True
            data = bytes(self.mem[addr : addr + nbytes])
            send_msg(self.sock, TYPE_READ_R, seq=msg["seq"], addr=addr, flags=AXI_RESP_OKAY, payload=data)
            return True
        if t == TYPE_WRITE_A:
            payload = msg["payload"]
            nbytes = struct.unpack_from("<I", payload, 0)[0]
            data = payload[4 : 4 + nbytes]
            strb = payload[4 + nbytes :]
            if addr + nbytes > len(self.mem):
                send_msg(self.sock, TYPE_WRITE_R, seq=msg["seq"], addr=addr, flags=AXI_RESP_DECERR)
                return True
            for i in range(nbytes):
                if (strb[i >> 3] >> (i & 7)) & 1:
                    self.mem[addr + i] = data[i]
            send_msg(self.sock, TYPE_WRITE_R, seq=msg["seq"], addr=addr, flags=AXI_RESP_OKAY)
            return True
        return False

    def mmio_write(self, addr: int, val: int) -> None:
        seq = self.seq
        self.seq += 1
        send_msg(self.sock, TYPE_MMIO_WRITE, seq=seq, addr=addr, flags=0xF, payload=struct.pack("<I", val))
        while True:
            msg = recv_msg(self.sock)
            if self._service_mem(msg):
                continue
            assert msg["type"] == TYPE_MMIO_WRITE_RSP and msg["seq"] == seq
            return

    def mmio_read(self, addr: int) -> int:
        seq = self.seq
        self.seq += 1
        send_msg(self.sock, TYPE_MMIO_READ, seq=seq, addr=addr)
        while True:
            msg = recv_msg(self.sock)
            if self._service_mem(msg):
                continue
            assert msg["type"] == TYPE_MMIO_READ_RSP and msg["seq"] == seq
            return struct.unpack("<I", msg["payload"])[0]

    def wait_idle(self, max_polls: int = 5000) -> int:
        for _ in range(max_polls):
            st = self.mmio_read(REG_CTRL_STATUS)
            if (st & CTRL_BUSY) == 0:
                return st
        raise TimeoutError("timed out waiting for CTRL_STATUS.BUSY == 0")

    def stage_insns(self, base: int, insns: list[int]) -> None:
        for i, insn in enumerate(insns):
            lo = insn & 0xFFFF_FFFF_FFFF_FFFF
            hi = (insn >> 64) & 0xFFFF_FFFF_FFFF_FFFF
            struct.pack_into("<QQ", self.mem, base + i * 16, lo, hi)

    def close(self) -> None:
        if self.sock is not None:
            try:
                send_msg(self.sock, TYPE_QUIT, seq=self.seq)
                while True:
                    msg = recv_msg(self.sock)
                    if self._service_mem(msg):
                        continue
                    if msg["type"] == TYPE_QUIT_ACK:
                        break
            except Exception:
                pass
            self.sock.close()
            self.sock = None
        if self.proc is not None:
            self.proc.wait(timeout=5.0)
            self.proc = None


# ---------------------------------------------------------------------------
# Helpers to build a small known-good golden job (M=1, N=8, K=128)
# ---------------------------------------------------------------------------
def pack_dep(pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    return ((pop_prev & 1) << 4) | ((pop_next & 1) << 5) | ((push_prev & 1) << 6) | ((push_next & 1) << 7)


def enc_load(dst_target, dst_bank, src_fmt, sram_slot, count_outer, count_inner, dram_addr,
             act_k_stride=0, pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    lo = (
        0x1 | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((dst_target & 0x7) << 8) | ((dst_bank & 1) << 11) | ((src_fmt & 3) << 12)
        | ((sram_slot & 0xFF) << 16) | ((count_outer & 0xFF) << 24)
        | ((count_inner & 0xFFFF) << 32) | ((act_k_stride & 0xFF) << 48)
    )
    hi = dram_addr & 0xFFFF_FFFF
    return (hi << 64) | lo


def enc_gemm(act_bank, wgt_bank, acc_bank, accum_en, k_groups, rows_m, cols_n,
             act_slot_base, act_k_stride, wgt_slot_base, pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    return (
        0x2 | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((act_bank & 1) << 8) | ((wgt_bank & 1) << 9) | ((acc_bank & 1) << 10)
        | ((accum_en & 1) << 11) | ((k_groups & 0xF) << 12) | ((rows_m & 0xFF) << 16)
        | ((cols_n & 0xFF) << 24) | ((act_slot_base & 0xFF) << 32)
        | ((act_k_stride & 0xFF) << 40) | ((wgt_slot_base & 3) << 48)
    )


def enc_store(acc_bank, aux_bank, rows_m, cols_n, dram_dst_addr, pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    lo = (
        0x3 | pack_dep(pop_prev, pop_next, push_prev, push_next)
        | ((acc_bank & 1) << 8) | ((aux_bank & 1) << 9)
        | ((rows_m & 0xFF) << 24) | ((cols_n & 0xFFFF) << 32)
    )
    hi = dram_dst_addr & 0xFFFF_FFFF
    return (hi << 64) | lo


def enc_sync(target_q, pop_prev=0, pop_next=0, push_prev=0, push_next=0) -> int:
    return 0x4 | pack_dep(pop_prev, pop_next, push_prev, push_next) | ((target_q & 3) << 8)


def enc_finish(pop_prev=0) -> int:
    return 0xF | ((pop_prev & 1) << 4)


def run_golden_job(sess: RemoteSession, out_addr: int, rows_m: int = 1, cols_n: int = 8) -> None:
    """Prepare and run a known-good INT8 (+1)*128 * (+1, scale=1.0) -> 128.0 BF16 (0x4300) job."""
    act_addr = 0x1000
    wgt_addr = 0x3000
    insn_addr = 0x0100

    for m in range(rows_m):
        for k in range(128):
            sess.mem[act_addr + m * 128 + k] = 1

    # N channels: scale = 1.0 (FP16 0x3C00), all 128 weight bits = 1 (+1) -> dot = +128.0 (BF16 0x4300)
    w_buf = bytearray()
    for _ in range(cols_n):
        w_buf.extend(struct.pack("<H", 0x3C00))
        w_buf.extend(b"\xFF" * 16)
    while len(w_buf) % 8 != 0:
        w_buf.append(0)
    sess.mem[wgt_addr : wgt_addr + len(w_buf)] = w_buf

    stride = ((cols_n * 2 + 7) // 8) * 8
    sess.mem[out_addr : out_addr + rows_m * stride] = b"\x00" * (rows_m * stride)

    insns = [
        enc_load(1, 0, 1, 0, rows_m, 1, act_addr, act_k_stride=rows_m, push_next=0),
        enc_load(0, 0, 0, 0, 1, cols_n, wgt_addr, push_next=1),
        enc_gemm(0, 0, 0, 0, 1, rows_m, cols_n, 0, rows_m, 0, pop_prev=1, push_next=1),
        enc_store(0, 0, rows_m, cols_n, out_addr, pop_prev=1),
        enc_finish(0),
    ]
    sess.stage_insns(insn_addr, insns)
    sess.mmio_write(REG_INSN_ADDR, insn_addr)
    sess.mmio_write(REG_INSN_COUNT, len(insns))
    sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)

    st = sess.wait_idle()
    assert (st & CTRL_DONE) != 0 and (st & CTRL_ERROR) == 0, f"golden job failed: status=0x{st:x}"
    for m in range(rows_m):
        for n in range(cols_n):
            got = struct.unpack_from("<H", sess.mem, out_addr + m * stride + n * 2)[0]
            assert got == 0x4300, f"golden mismatch at ({m},{n}): got 0x{got:04x}, exp 0x4300"


def main() -> int:
    server_bin = Path(__file__).resolve().parent.parent / "build" / "Vbnn_sim_top"
    if not server_bin.exists():
        print(f"ERROR: remote_sim binary not found at {server_bin}", file=sys.stderr)
        return 1

    print(f"Running Q1-NPU v3 error & soft-reset DRAIN suite against {server_bin}...")
    sess = RemoteSession(server_bin, mmio_poll_cycles=16)
    try:
        core_id = sess.mmio_read(REG_CORE_ID)
        assert core_id == CORE_MAGIC_V3, f"expected Q1V3 (0x{CORE_MAGIC_V3:08x}), got 0x{core_id:08x}"
        sess.mmio_write(REG_DATA_BASE_LO, 0)
        sess.mmio_write(REG_DATA_BASE_HI, 0)

        # Scenario A: DECODE_ERR (missing OP_FINISH at last instruction) -> DRAIN -> retain ERROR -> recover
        bad_insns = [enc_sync(0)]  # last instruction is not OP_FINISH!
        sess.stage_insns(0x0200, bad_insns)
        sess.mmio_write(REG_INSN_ADDR, 0x0200)
        sess.mmio_write(REG_INSN_COUNT, len(bad_insns))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_idle()
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & CTRL_ERROR) != 0 and (st & CTRL_DONE) == 0, f"DECODE_ERR status mismatch: 0x{st:x}"
        assert err == ERR_DECODE, f"expected ERR_DECODE (0x1), got 0x{err:x}"
        run_golden_job(sess, out_addr=0x10000)
        print("  PASS test_decode_err_drain_and_recovery")

        # Scenario B: SEM_OVERFLOW_ERR (256 pushes to sem_l2c) -> DRAIN -> recover
        ovf_insns = [enc_sync(0, push_next=1) for _ in range(256)] + [enc_finish(0)]
        sess.stage_insns(0x20000, ovf_insns)
        sess.mmio_write(REG_INSN_ADDR, 0x20000)
        sess.mmio_write(REG_INSN_COUNT, len(ovf_insns))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_idle()
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & CTRL_ERROR) != 0 and (st & CTRL_DONE) == 0, f"SEM_OVERFLOW status mismatch: 0x{st:x}"
        assert err == ERR_SEM_OVERFLOW, f"expected ERR_SEM_OVERFLOW (0x2), got 0x{err:x}"
        run_golden_job(sess, out_addr=0x11000)
        print("  PASS test_sem_overflow_drain_and_recovery")

        # Scenario C: BUSY_LAUNCH_ERR (duplicate LAUNCH during active run does not abort active job!)
        rows_m, cols_n = 8, 64
        act_addr, wgt_addr, out_addr, insn_addr = 0x1000, 0x3000, 0x12000, 0x0300
        for m in range(rows_m):
            for k in range(128):
                sess.mem[act_addr + m * 128 + k] = 1
        w_buf = bytearray()
        for _ in range(cols_n):
            w_buf.extend(struct.pack("<H", 0x3C00))
            w_buf.extend(b"\xFF" * 16)
        sess.mem[wgt_addr : wgt_addr + len(w_buf)] = w_buf
        stride = ((cols_n * 2 + 7) // 8) * 8
        sess.mem[out_addr : out_addr + rows_m * stride] = b"\x00" * (rows_m * stride)
        long_insns = [
            enc_load(1, 0, 1, 0, rows_m, 1, act_addr, act_k_stride=rows_m, push_next=0),
            enc_load(0, 0, 0, 0, 1, cols_n, wgt_addr, push_next=1),
            enc_gemm(0, 0, 0, 0, 1, rows_m, cols_n, 0, rows_m, 0, pop_prev=1, push_next=1),
            enc_store(0, 0, rows_m, cols_n, out_addr, pop_prev=1),
            enc_finish(0),
        ]
        sess.stage_insns(insn_addr, long_insns)
        sess.mmio_write(REG_INSN_ADDR, insn_addr)
        sess.mmio_write(REG_INSN_COUNT, len(long_insns))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        # Immediately issue a duplicate LAUNCH while BUSY!
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_idle()
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & CTRL_DONE) != 0, f"active job should still report DONE after BUSY_LAUNCH_ERR: st=0x{st:x}"
        assert (st & CTRL_ERROR) != 0 and (err == ERR_BUSY_LAUNCH), f"expected ERR_BUSY_LAUNCH, got st=0x{st:x} err=0x{err:x}"
        for m in range(rows_m):
            for n in range(cols_n):
                got = struct.unpack_from("<H", sess.mem, out_addr + m * stride + n * 2)[0]
                assert got == 0x4300, f"active job output corrupted at ({m},{n}): 0x{got:04x}"
        print("  PASS test_busy_launch_err_nonfatal")

        # Scenario D: Mid-flight SOFT_RESET during active DMA traffic -> DRAIN -> clean status -> recover
        sess.mmio_write(REG_INSN_ADDR, insn_addr)
        sess.mmio_write(REG_INSN_COUNT, len(long_insns))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        # Wait a couple MMIO polls so DMA read/compute/write is mid-flight, then assert SOFT_RESET
        _ = sess.mmio_read(REG_CTRL_STATUS)
        sess.mmio_write(REG_CTRL_STATUS, CTRL_SOFT_RESET)
        st = sess.wait_idle()
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & (CTRL_BUSY | CTRL_DONE | CTRL_ERROR)) == 0, f"SOFT_RESET did not clear status: 0x{st:x}"
        assert err == 0, f"SOFT_RESET did not clear ERR_CODE: 0x{err:x}"
        run_golden_job(sess, out_addr=0x14000)
        print("  PASS test_midflight_soft_reset_drain_and_recovery")

        print("ALL Q1-NPU v3 ERROR & DRAIN TESTS PASSED!")
        return 0
    finally:
        sess.close()


if __name__ == "__main__":
    raise SystemExit(main())
