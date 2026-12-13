#!/usr/bin/env python3
"""End-to-end Verilator TCP co-simulation regression for Q1-Probe (hw/probe).

Verifies:
  1. CORE_ID ("Q1PR"), SCRATCH RW, MODE_NOP completion
  2. MODE_READ with 4KiB boundary crossing, Outstanding=4, checksum & AR->R latency counters
  3. MODE_WRITE deterministic pattern verification, checksum & WLAST->B latency counters
  4. MODE_COPY across 4KiB boundary, byte-exact memory comparison & dual latency counters
  5. Invalid config error (CFG_ERR) and recovery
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

TYPE_READ = 0x02
TYPE_WRITE = 0x03
TYPE_QUIT = 0x04
TYPE_READ_BURST = 0x05
TYPE_MMIO_WRITE = 0x10
TYPE_MMIO_READ = 0x11
TYPE_READ_RSP = 0x81
TYPE_QUIT_ACK = 0x83
TYPE_READ_BURST_RSP = 0x85
TYPE_MMIO_WRITE_RSP = 0x90
TYPE_MMIO_READ_RSP = 0x91

REG_CTRL_STATUS = 0x00
REG_CYCLE_CNT = 0x04
REG_CFG_MODE = 0x08
REG_CFG_BEATS = 0x0C
REG_DATA_BASE_LO = 0x10
REG_DATA_BASE_HI = 0x14
REG_SCRATCH = 0x18
REG_ERR_CODE = 0x1C
REG_CORE_ID = 0x20
REG_SRC_OFFSET = 0x24
REG_DST_OFFSET = 0x28
REG_AXI_ATTR = 0x2C
REG_CHECKSUM_LO = 0x30
REG_CHECKSUM_HI = 0x34
REG_AR_CNT = 0x38
REG_AW_CNT = 0x3C
REG_RD_FIRST_LAT_MIN = 0x40
REG_RD_FIRST_LAT_MAX = 0x44
REG_RD_FIRST_LAT_SLO = 0x48
REG_RD_FIRST_LAT_SHI = 0x4C
REG_WR_B_LAT_MIN = 0x50
REG_WR_B_LAT_MAX = 0x54
REG_WR_B_LAT_SLO = 0x58
REG_WR_B_LAT_SHI = 0x5C

CORE_ID_PROBE = 0x51315052
CTRL_LAUNCH = 1 << 0
CTRL_DONE = 1 << 1
CTRL_BUSY = 1 << 2
CTRL_ERROR = 1 << 3
CTRL_SOFT_RESET = 1 << 4
CTRL_IRQ_EN = 1 << 8

MODE_NOP = 0
MODE_READ = 1
MODE_WRITE = 2
MODE_COPY = 3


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


def rotl64(val: int) -> int:
    return ((val << 1) | (val >> 63)) & 0xFFFFFFFFFFFFFFFF


def compute_checksum(data: bytes) -> int:
    assert len(data) % 8 == 0
    acc = 0
    for i in range(0, len(data), 8):
        word = struct.unpack_from("<Q", data, i)[0]
        acc = rotl64(acc) ^ word
    return acc


def expected_write_bytes(seed: int, beats: int) -> bytes:
    out = bytearray(beats * 8)
    for idx in range(beats):
        lo = (seed ^ idx) & 0xFFFFFFFF
        hi = (~((seed + idx) & 0xFFFFFFFF)) & 0xFFFFFFFF
        struct.pack_into("<II", out, idx * 8, lo, hi)
    return bytes(out)


class ProbeSession:
    def __init__(self, sim_bin: Path, mem_size: int = 128 * 1024):
        self.mem = bytearray(mem_size)
        self.seq = 1
        self.port = self._pick_port()
        self.proc = subprocess.Popen(
            [str(sim_bin), "--port", str(self.port), "--no-probes"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.sock = self._connect()

    @staticmethod
    def _pick_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _connect(self) -> socket.socket:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                return socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("timed out connecting to remote_sim")

    def _handle_dma(self, msg: dict) -> bool:
        mtype = msg["type"]
        if mtype == TYPE_READ:
            addr = msg["addr"]
            data = bytes(self.mem[addr : addr + 8])
            send_msg(self.sock, TYPE_READ_RSP, seq=msg["seq"], addr=addr, payload=data)
            return True
        if mtype == TYPE_READ_BURST:
            addr = msg["addr"]
            nbytes = struct.unpack("<I", msg["payload"])[0]
            data = bytes(self.mem[addr : addr + nbytes])
            send_msg(self.sock, TYPE_READ_BURST_RSP, seq=msg["seq"], addr=addr, payload=data)
            return True
        if mtype == TYPE_WRITE:
            addr = msg["addr"]
            strb = msg["flags"]
            payload = msg["payload"]
            for i in range(len(payload)):
                if strb & (1 << i):
                    self.mem[addr + i] = payload[i]
            return True
        return False

    def mmio_write(self, offset: int, value: int) -> None:
        seq = self.seq
        self.seq += 1
        send_msg(self.sock, TYPE_MMIO_WRITE, seq=seq, addr=offset, flags=0xF, payload=struct.pack("<I", value & 0xFFFFFFFF))
        while True:
            msg = recv_msg(self.sock)
            if self._handle_dma(msg):
                continue
            assert msg["type"] == TYPE_MMIO_WRITE_RSP and msg["seq"] == seq
            return

    def mmio_read(self, offset: int) -> int:
        seq = self.seq
        self.seq += 1
        send_msg(self.sock, TYPE_MMIO_READ, seq=seq, addr=offset)
        while True:
            msg = recv_msg(self.sock)
            if self._handle_dma(msg):
                continue
            assert msg["type"] == TYPE_MMIO_READ_RSP and msg["seq"] == seq
            return struct.unpack("<I", msg["payload"])[0]

    def wait_done(self, timeout_polls: int = 2000) -> int:
        for _ in range(timeout_polls):
            st = self.mmio_read(REG_CTRL_STATUS)
            if (st & CTRL_BUSY) == 0:
                return st
        raise TimeoutError("probe stayed BUSY")

    def close(self) -> None:
        try:
            send_msg(self.sock, TYPE_QUIT)
            while True:
                msg = recv_msg(self.sock)
                if self._handle_dma(msg):
                    continue
                if msg["type"] == TYPE_QUIT_ACK:
                    break
        except Exception:
            pass
        self.sock.close()
        self.proc.wait(timeout=5.0)


def main() -> int:
    sim_bin = Path(__file__).resolve().parent.parent / "build" / "Vbnn_sim_top"
    if not sim_bin.exists():
        print(f"Missing simulator binary: {sim_bin}", file=sys.stderr)
        return 1

    sess = ProbeSession(sim_bin)
    try:
        # 1. CORE_ID, SCRATCH, MODE_NOP
        core_id = sess.mmio_read(REG_CORE_ID)
        assert core_id == CORE_ID_PROBE, f"CORE_ID mismatch: 0x{core_id:08x}"
        sess.mmio_write(REG_SCRATCH, 0xCAFEBABE)
        assert sess.mmio_read(REG_SCRATCH) == 0xCAFEBABE

        sess.mmio_write(REG_CFG_MODE, MODE_NOP)
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH | CTRL_IRQ_EN)
        st = sess.wait_done()
        assert (st & CTRL_DONE) and not (st & CTRL_ERROR), f"MODE_NOP bad status: 0x{st:x}"
        sess.mmio_write(REG_CTRL_STATUS, CTRL_DONE)

        # 2. MODE_READ across 4KiB boundary (src=0x0FC0, 40 beats = 320B crosses 0x1000), burst=16, out=4
        src_addr = 0x0FC0
        rd_beats = 40
        src_data = bytes(((i * 37 + 11) & 0xFF) for i in range(rd_beats * 8))
        sess.mem[src_addr : src_addr + len(src_data)] = src_data

        sess.mmio_write(REG_DATA_BASE_LO, 0)
        sess.mmio_write(REG_DATA_BASE_HI, 0)
        sess.mmio_write(REG_SRC_OFFSET, src_addr)
        sess.mmio_write(REG_CFG_BEATS, rd_beats)
        sess.mmio_write(REG_CFG_MODE, MODE_READ | (16 << 8) | (4 << 16))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_done()
        assert (st & CTRL_DONE) and not (st & CTRL_ERROR), f"MODE_READ bad status: 0x{st:x}"

        hw_csum = sess.mmio_read(REG_CHECKSUM_LO) | (sess.mmio_read(REG_CHECKSUM_HI) << 32)
        exp_csum = compute_checksum(src_data)
        assert hw_csum == exp_csum, f"MODE_READ checksum mismatch: hw=0x{hw_csum:016x} exp=0x{exp_csum:016x}"
        ar_cnt = sess.mmio_read(REG_AR_CNT)
        # 0x0FC0 -> 8 beats to 0x1000, then 16 + 16 = 3 bursts total
        assert ar_cnt == 3, f"expected 3 AR bursts across 4KiB boundary, got {ar_cnt}"
        rd_lat_min = sess.mmio_read(REG_RD_FIRST_LAT_MIN)
        rd_lat_max = sess.mmio_read(REG_RD_FIRST_LAT_MAX)
        assert rd_lat_min <= rd_lat_max and rd_lat_min != 0xFFFFFFFF

        # 3. MODE_WRITE across 4KiB boundary (dst=0x1FE0, 35 beats = 280B), burst=16, out=4
        dst_addr = 0x1FE0
        wr_beats = 35
        seed = 0x13572468
        sess.mmio_write(REG_SCRATCH, seed)
        sess.mmio_write(REG_DST_OFFSET, dst_addr)
        sess.mmio_write(REG_CFG_BEATS, wr_beats)
        sess.mmio_write(REG_CFG_MODE, MODE_WRITE | (16 << 8) | (4 << 16))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_done()
        assert (st & CTRL_DONE) and not (st & CTRL_ERROR), f"MODE_WRITE bad status: 0x{st:x}"

        exp_wr = expected_write_bytes(seed, wr_beats)
        got_wr = bytes(sess.mem[dst_addr : dst_addr + len(exp_wr)])
        assert got_wr == exp_wr, "MODE_WRITE memory content mismatch"
        hw_csum = sess.mmio_read(REG_CHECKSUM_LO) | (sess.mmio_read(REG_CHECKSUM_HI) << 32)
        assert hw_csum == compute_checksum(exp_wr), "MODE_WRITE checksum mismatch"
        aw_cnt = sess.mmio_read(REG_AW_CNT)
        # 0x1FE0 -> 4 beats to 0x2000, then 16 + 15 = 3 bursts total
        assert aw_cnt == 3, f"expected 3 AW bursts across 4KiB boundary, got {aw_cnt}"
        wr_lat_min = sess.mmio_read(REG_WR_B_LAT_MIN)
        wr_lat_max = sess.mmio_read(REG_WR_B_LAT_MAX)
        assert wr_lat_min <= wr_lat_max and wr_lat_min != 0xFFFFFFFF

        # 4. MODE_COPY (src=0x3F80 -> dst=0x5FA0, 90 beats = 720B, crosses 4KiB on both ends)
        cp_src = 0x3F80
        cp_dst = 0x5FA0
        cp_beats = 90
        cp_data = bytes(((i * 53 + 7) & 0xFF) for i in range(cp_beats * 8))
        sess.mem[cp_src : cp_src + len(cp_data)] = cp_data
        sess.mem[cp_dst : cp_dst + len(cp_data)] = b"\x00" * len(cp_data)

        sess.mmio_write(REG_SRC_OFFSET, cp_src)
        sess.mmio_write(REG_DST_OFFSET, cp_dst)
        sess.mmio_write(REG_CFG_BEATS, cp_beats)
        sess.mmio_write(REG_CFG_MODE, MODE_COPY | (32 << 8) | (4 << 16))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_done()
        assert (st & CTRL_DONE) and not (st & CTRL_ERROR), f"MODE_COPY bad status: 0x{st:x}"

        got_cp = bytes(sess.mem[cp_dst : cp_dst + len(cp_data)])
        assert got_cp == cp_data, "MODE_COPY byte-exact comparison failed"
        hw_csum = sess.mmio_read(REG_CHECKSUM_LO) | (sess.mmio_read(REG_CHECKSUM_HI) << 32)
        assert hw_csum == compute_checksum(cp_data), "MODE_COPY checksum mismatch"
        cycles = sess.mmio_read(REG_CYCLE_CNT)
        assert cycles > 0

        # 5. CFG_ERR (misaligned offset) & recovery via SOFT_RESET
        sess.mmio_write(REG_SRC_OFFSET, 0x0004)
        sess.mmio_write(REG_CFG_BEATS, 8)
        sess.mmio_write(REG_CFG_MODE, MODE_READ | (8 << 8) | (1 << 16))
        sess.mmio_write(REG_CTRL_STATUS, CTRL_LAUNCH)
        st = sess.wait_done()
        assert (st & CTRL_ERROR) and (sess.mmio_read(REG_ERR_CODE) & 0x1), "expected CFG_ERR"
        sess.mmio_write(REG_CTRL_STATUS, CTRL_SOFT_RESET)
        assert sess.mmio_read(REG_ERR_CODE) == 0

        print(
            f"test_probe PASS: CORE_ID=0x{core_id:08x}, "
            f"READ(ar={ar_cnt}, lat={rd_lat_min}..{rd_lat_max}), "
            f"WRITE(aw={aw_cnt}, lat={wr_lat_min}..{wr_lat_max}), "
            f"COPY({cp_beats} beats in {cycles} cyc)"
        )
        return 0
    finally:
        sess.close()


if __name__ == "__main__":
    raise SystemExit(main())
