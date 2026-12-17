#!/usr/bin/env python3
"""Direct-protocol AXI4 error injection & DRAIN recovery suite for Q1-NPU v4.

Connects directly to hw/sim/remote_sim (bypassing sw/driver) and exercises:
  1. Fetch READ_R DECERR (beat 0) -> ERR_RD_RESP, DRAIN, clean recovery
  2. Load READ_R SLVERR mid-burst (FLAG_HAS_ERR_BEAT, err_beat=1 and err_beat=3)
     -> covers both 128-bit mid-burst and 64-bit NARROW low-OKAY / high-SLVERR
  3. Multi-outstanding Load READ_R SLVERR under +ddr_profile=ddr4_zu3eg
     -> verifies full in-flight AXI drain without deadlock and clean recovery
  4. Store WRITE_R SLVERR & DECERR on final sub-burst
     -> verifies ERR_WR_RESP with DONE=0 (no premature retirement) and recovery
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
FLAG_HAS_ERR_BEAT = 0x04

REG_CTRL = 0x00
REG_INSN_ADDR = 0x08
REG_INSN_COUNT = 0x0C
REG_DATA_BASE_LO = 0x10
REG_DATA_BASE_HI = 0x14
REG_RETIRED = 0x18
REG_ERR_CODE = 0x1C
REG_CORE_ID = 0x20

CORE_ID_V4 = 0x51315634
CTRL_START = 1 << 0
CTRL_DONE = 1 << 1
CTRL_BUSY = 1 << 2
CTRL_ERROR = 1 << 3
CTRL_RESET = 1 << 4

ERR_RD_RESP = 1 << 2
ERR_WR_RESP = 1 << 3

Q_LOAD = 0
Q_STORE = 3


def sem_bit(self_q: int, peer_q: int) -> int:
    return 1 << (peer_q if peer_q < self_q else peer_q - 1)


def pack_insn(opcode: int, pop: int = 0, push: int = 0) -> int:
    return (opcode & 0xF) | ((pop & 0x7) << 4) | ((push & 0x7) << 7)


def enc_load_vsp(bank: int, offset: int, addr: int, count: int,
                 pop: int = 0, push: int = 0, rows: int = 1, stride: int = 0) -> int:
    v = pack_insn(0x1, pop, push)
    v |= (2 & 0x3) << 10       # LD_VSP
    v |= (bank & 0x3) << 12
    v |= (offset & 0x3FF) << 16
    v |= (addr & 0xFFFFFFFF) << 32
    v |= (stride & 0xFFFFFFFF) << 64
    v |= (rows & 0xFFFF) << 96
    v |= (count & 0xFFFF) << 112
    return v


def enc_store_vsp(bank: int, offset: int, addr: int, byte_count: int,
                  pop: int = 0, push: int = 0, rows: int = 1, stride: int = 0) -> int:
    v = pack_insn(0x7, pop, push)
    v |= (bank & 0x3) << 12
    v |= (offset & 0x3FF) << 16
    v |= (addr & 0xFFFFFFFF) << 32
    v |= (stride & 0xFFFFFFFF) << 64
    v |= (rows & 0xFFFF) << 96
    v |= (byte_count & 0xFFFF) << 112
    return v


def enc_finish() -> int:
    return pack_insn(0xF)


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


def send_msg(sock: socket.socket, mtype: int, seq: int = 0, addr: int = 0,
             flags: int = 0, payload: bytes = b"") -> None:
    sock.sendall(HEADER.pack(MAGIC, mtype, flags, seq, addr, len(payload)) + payload)


def poison_bytes(n: int) -> bytes:
    return (b"\xEF\xBE\xAD\xDE" * ((n + 3) // 4))[:n]


class DirectV4Session:
    def __init__(self, sim_bin: Path, mem_size: int = 256 * 1024,
                 extra_args: list[str] | None = None) -> None:
        self.mem = bytearray(mem_size)
        self.seq = 1
        self.read_hook = None   # optional fn(addr, nbytes, beat_bytes) -> (resp, err_beat_or_None)
        self.write_hook = None  # optional fn(addr, nbytes, beat_bytes) -> resp
        self.rd_bursts_seen = 0
        self.wr_bursts_seen = 0

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

        cmd = [str(sim_bin), "--port", str(self.port), "--mmio-poll-cycles", "16"]
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self.sock: socket.socket | None = None
        for _ in range(100):
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"remote_sim exited early ({self.proc.returncode}):\n{out}")
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                break
            except OSError:
                time.sleep(0.05)
        if self.sock is None:
            raise RuntimeError("failed to connect to remote_sim")

    def _service_dma(self, msg: dict) -> bool:
        t = msg["type"]
        addr = msg["addr"]
        beat_bytes = msg["flags"]
        if t == TYPE_READ_A:
            self.rd_bursts_seen += 1
            nbytes = struct.unpack("<I", msg["payload"])[0]
            resp, err_beat = AXI_RESP_OKAY, None
            if self.read_hook is not None:
                resp, err_beat = self.read_hook(addr, nbytes, beat_bytes)
            elif addr + nbytes > len(self.mem):
                resp, err_beat = AXI_RESP_DECERR, None

            if resp == AXI_RESP_OKAY:
                data = bytes(self.mem[addr : addr + nbytes])
                send_msg(self.sock, TYPE_READ_R, seq=msg["seq"], addr=addr,
                         flags=AXI_RESP_OKAY, payload=data)
            else:
                if err_beat is not None:
                    good = min(err_beat * beat_bytes, nbytes)
                    prefix = bytes(self.mem[addr : addr + good]) if addr + good <= len(self.mem) else poison_bytes(good)
                    payload = prefix + poison_bytes(nbytes - good) + bytes([err_beat & 0xFF])
                    flags = resp | FLAG_HAS_ERR_BEAT
                else:
                    payload = poison_bytes(nbytes)
                    flags = resp
                send_msg(self.sock, TYPE_READ_R, seq=msg["seq"], addr=addr,
                         flags=flags, payload=payload)
            return True

        if t == TYPE_WRITE_A:
            self.wr_bursts_seen += 1
            payload = msg["payload"]
            nbytes = struct.unpack_from("<I", payload, 0)[0]
            data = payload[4 : 4 + nbytes]
            strb = payload[4 + nbytes :]
            resp = AXI_RESP_OKAY
            if self.write_hook is not None:
                resp = self.write_hook(addr, nbytes, beat_bytes)
            elif addr + nbytes > len(self.mem):
                resp = AXI_RESP_DECERR

            if resp == AXI_RESP_OKAY:
                for i in range(nbytes):
                    if (strb[i >> 3] >> (i & 7)) & 1:
                        self.mem[addr + i] = data[i]
            send_msg(self.sock, TYPE_WRITE_R, seq=msg["seq"], addr=addr, flags=resp)
            return True

        return False

    def mmio_write(self, reg: int, val: int) -> None:
        seq = self.seq
        self.seq = (self.seq + 1) & 0xFFFF
        send_msg(self.sock, TYPE_MMIO_WRITE, seq=seq, addr=reg, flags=0xF,
                 payload=struct.pack("<I", val & 0xFFFFFFFF))
        while True:
            msg = recv_msg(self.sock)
            if self._service_dma(msg):
                continue
            assert msg["type"] == TYPE_MMIO_WRITE_RSP and msg["seq"] == seq
            return

    def mmio_read(self, reg: int) -> int:
        seq = self.seq
        self.seq = (self.seq + 1) & 0xFFFF
        send_msg(self.sock, TYPE_MMIO_READ, seq=seq, addr=reg)
        while True:
            msg = recv_msg(self.sock)
            if self._service_dma(msg):
                continue
            assert msg["type"] == TYPE_MMIO_READ_RSP and msg["seq"] == seq
            return struct.unpack("<I", msg["payload"])[0]

    def wait_idle(self, max_polls: int = 5000) -> int:
        for _ in range(max_polls):
            st = self.mmio_read(REG_CTRL)
            if (st & CTRL_BUSY) == 0:
                return st
        raise TimeoutError("timed out waiting for BUSY == 0")

    def stage_insns(self, base: int, insns: list[int]) -> None:
        for i, insn in enumerate(insns):
            lo = insn & 0xFFFF_FFFF_FFFF_FFFF
            hi = (insn >> 64) & 0xFFFF_FFFF_FFFF_FFFF
            struct.pack_into("<QQ", self.mem, base + i * 16, lo, hi)

    def launch(self, insn_addr: int, count: int) -> int:
        self.mmio_write(REG_INSN_ADDR, insn_addr)
        self.mmio_write(REG_INSN_COUNT, count)
        self.mmio_write(REG_CTRL, CTRL_START)
        return self.wait_idle()

    def verify_recovery_copy(self, tag: int) -> None:
        """Run a clean LOAD -> STORE roundtrip after an error to prove full recovery."""
        self.read_hook = None
        self.write_hook = None
        self.mmio_write(REG_CTRL, CTRL_ERROR | CTRL_DONE)
        assert self.mmio_read(REG_ERR_CODE) == 0

        src, dst, cmd = 0x4000, 0x6000, 0x1000
        pattern = bytes(((i * 29 + tag * 7) & 0xFF) for i in range(128))
        self.mem[src : src + 128] = pattern
        self.mem[dst : dst + 128] = b"\x00" * 128
        insns = [
            enc_load_vsp(0, 0, src, 8, push=sem_bit(Q_LOAD, Q_STORE)),
            enc_store_vsp(0, 0, dst, 128, pop=sem_bit(Q_STORE, Q_LOAD)),
            enc_finish(),
        ]
        self.stage_insns(cmd, insns)
        st = self.launch(cmd, len(insns))
        assert (st & CTRL_DONE) and not (st & CTRL_ERROR), f"recovery failed: st=0x{st:x}"
        assert self.mmio_read(REG_ERR_CODE) == 0
        assert bytes(self.mem[dst : dst + 128]) == pattern, "recovery copy data mismatch"

    def close(self) -> None:
        if self.sock is not None:
            try:
                send_msg(self.sock, TYPE_QUIT, seq=self.seq)
                while True:
                    msg = recv_msg(self.sock)
                    if self._service_dma(msg):
                        continue
                    if msg["type"] == TYPE_QUIT_ACK:
                        break
            except Exception:
                pass
            self.sock.close()
            self.sock = None
        if self.proc is not None:
            self.proc.wait(timeout=5.0)
            assert self.proc.returncode == 0, f"remote_sim exited with {self.proc.returncode}"
            self.proc = None


def run_suite(sim_bin: Path, extra_args: list[str] | None = None, label: str = "ideal") -> None:
    sess = DirectV4Session(sim_bin, extra_args=extra_args)
    try:
        assert sess.mmio_read(REG_CORE_ID) == CORE_ID_V4
        sess.mmio_write(REG_DATA_BASE_LO, 0)
        sess.mmio_write(REG_DATA_BASE_HI, 0)

        # 1. Fetch DECERR (out-of-range instruction stream address)
        st = sess.launch(0x0010_0000, 2)
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & CTRL_ERROR) and not (st & CTRL_DONE), f"fetch DECERR bad status: 0x{st:x}"
        assert err == ERR_RD_RESP, f"expected ERR_RD_RESP, got 0x{err:x}"
        sess.verify_recovery_copy(tag=1)
        print(f"  [{label}] PASS fetch READ_R DECERR + recovery")

        # 2. Load mid-burst SLVERR (err_beat=1 and err_beat=3)
        for err_beat in (1, 3):
            cmd, src = 0x1000, 0x8000
            sess.stage_insns(cmd, [enc_load_vsp(0, 0, src, 16), enc_finish()])

            def _mid_burst_hook(addr, nbytes, beat_bytes, target=src, eb=err_beat):
                if addr == target:
                    return (AXI_RESP_SLVERR, eb)
                return (AXI_RESP_OKAY, None)

            sess.read_hook = _mid_burst_hook
            st = sess.launch(cmd, 2)
            err = sess.mmio_read(REG_ERR_CODE)
            assert (st & CTRL_ERROR) and not (st & CTRL_DONE), f"mid-burst SLVERR bad status: 0x{st:x}"
            assert err == ERR_RD_RESP, f"expected ERR_RD_RESP, got 0x{err:x}"
            sess.verify_recovery_copy(tag=10 + err_beat)
            print(f"  [{label}] PASS load READ_R SLVERR mid-burst (err_beat={err_beat}) + recovery")

        # 3. Multi-outstanding Load SLVERR on first data burst while subsequent bursts are queued
        cmd, src = 0x1000, 0x10000
        # 4 consecutive 64-word (1 KiB) loads -> triggers multiple outstanding AR bursts
        insns = [enc_load_vsp(0, 0, src + i * 1024, 64) for i in range(4)] + [enc_finish()]
        sess.stage_insns(cmd, insns)
        hit = {"count": 0}

        def _multi_out_hook(addr, nbytes, beat_bytes):
            if addr >= src:
                hit["count"] += 1
                if hit["count"] == 1:
                    return (AXI_RESP_SLVERR, 2)
            return (AXI_RESP_OKAY, None)

        sess.read_hook = _multi_out_hook
        st = sess.launch(cmd, len(insns))
        err = sess.mmio_read(REG_ERR_CODE)
        assert (st & CTRL_ERROR) and not (st & CTRL_DONE), f"multi-out SLVERR bad status: 0x{st:x}"
        assert err == ERR_RD_RESP, f"expected ERR_RD_RESP, got 0x{err:x}"
        sess.verify_recovery_copy(tag=20)
        print(f"  [{label}] PASS multi-outstanding load SLVERR drain (seen={hit['count']} bursts) + recovery")

        # 4. Store WRITE_R SLVERR and DECERR on final sub-burst (must suppress DONE!)
        for name, resp in (("SLVERR", AXI_RESP_SLVERR), ("DECERR", AXI_RESP_DECERR)):
            cmd, src, dst = 0x1000, 0x4000, 0x20000
            # 64 words = 1024 B -> split into two 512 B write sub-bursts; fail on the 2nd (final) sub-burst!
            insns = [
                enc_load_vsp(1, 0, src, 64, push=sem_bit(Q_LOAD, Q_STORE)),
                enc_store_vsp(1, 0, dst, 1024, pop=sem_bit(Q_STORE, Q_LOAD)),
                enc_finish(),
            ]
            sess.stage_insns(cmd, insns)
            wr_seen = {"n": 0}

            def _wr_hook(addr, nbytes, beat_bytes, code=resp):
                wr_seen["n"] += 1
                if addr >= dst + 512:
                    return code
                return AXI_RESP_OKAY

            sess.write_hook = _wr_hook
            st = sess.launch(cmd, len(insns))
            err = sess.mmio_read(REG_ERR_CODE)
            assert wr_seen["n"] >= 2, f"expected >=2 write sub-bursts, got {wr_seen['n']}"
            assert (st & CTRL_ERROR) and not (st & CTRL_DONE), (
                f"store final-burst {name} must not set DONE: st=0x{st:x}"
            )
            assert err == ERR_WR_RESP, f"expected ERR_WR_RESP, got 0x{err:x}"
            sess.verify_recovery_copy(tag=30 + resp)
            print(f"  [{label}] PASS store final-subburst WRITE_R {name} (DONE suppressed) + recovery")
    finally:
        sess.close()


def main() -> int:
    sim_bin = Path(__file__).resolve().parent.parent / "build" / "Vbnn_sim_top"
    if not sim_bin.exists():
        print(f"ERROR: remote_sim binary not found at {sim_bin}", file=sys.stderr)
        return 1

    print(f"Running Q1-NPU v4 AXI error & drain suite against {sim_bin}...")
    run_suite(sim_bin, extra_args=None, label="ideal")
    run_suite(sim_bin, extra_args=["+ddr_profile=ddr4_zu3eg"], label="ddr4_zu3eg")
    print("ALL Q1-NPU v4 AXI ERROR & DRAIN TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
