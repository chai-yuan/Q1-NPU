"""Direct remote_sim client shared by protocol tests. See ../PROTOCOL.md."""

import socket
import struct
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

MAGIC = 0x424E4E53
HEADER = struct.Struct("<IBBHII")
U32 = struct.Struct("<I")
READ, WRITE, QUIT, MMIO_WRITE, MMIO_READ = 2, 3, 4, 0x10, 0x11
OKAY, SLVERR, DECERR, HAS_ERR_BEAT = 0, 2, 3, 4
CTRL, CORE_ID = 0, 0x20
START, DONE, BUSY, ERROR, RESET = 1, 2, 4, 8, 16


def sim_path():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    return Path(__file__).resolve().parents[1] / "build" / "Vbnn_sim_top"


@contextmanager
def session(binary, *args):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = listener.getsockname()
    cmd = [str(binary), "--port", str(address[1]), "--mmio-poll-cycles", "16", *args]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(proc.stdout.read())
                try:
                    sock = socket.create_connection(address, timeout=5)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            else:
                raise TimeoutError("remote_sim did not start")
            with sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                client = Client(sock)
                yield client
                client.request(QUIT)
            client.output, _ = proc.communicate(timeout=5)
            if proc.returncode:
                raise RuntimeError(f"remote_sim exited with {proc.returncode}\n{client.output}")
        finally:
            if proc.poll() is None:
                proc.kill()


class Client:
    def __init__(self, sock):
        self.sock = sock
        self.mem = bytearray(256 * 1024)
        self.seq = 0
        self.reads = self.writes = 0
        self.read_hook = self.write_hook = None

    def recv(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self.sock.recv(size - len(data))
            if not chunk:
                raise EOFError("remote_sim closed the connection")
            data.extend(chunk)
        return bytes(data)

    def send(self, op, flags, seq, addr, payload):
        self.sock.sendall(HEADER.pack(MAGIC, op, flags, seq, addr, len(payload)) + payload)

    def request(self, op, addr=0, flags=0, data=b""):
        self.seq = (self.seq + 1) & 0xffff
        self.send(op, flags, self.seq, addr, data)
        while True:
            magic, kind, flags, seq, addr, size = HEADER.unpack(self.recv(HEADER.size))
            assert magic == MAGIC and size <= 1 << 20
            payload = self.recv(size)
            if kind == op | 0x80:
                assert not flags and seq == (0 if op == QUIT else self.seq)
                assert size == (4 if op == MMIO_READ else 0)
                return payload
            # The simulator blocks on each burst while an MMIO request is pending.
            assert kind in (READ, WRITE) and flags in (8, 16)
            resp, reply = self.dma(kind, addr, flags, payload)
            self.send(kind | 0x80, resp, seq, addr, reply)

    def dma(self, kind, addr, beat, payload):
        size, = U32.unpack_from(payload)
        assert 0 < size <= 256 * beat and size % beat == 0
        assert len(payload) == (4 if kind == READ else 4 + size + size // 8)
        if addr + size > len(self.mem):
            return DECERR, bytes(size) if kind == READ else b""
        if kind == READ:
            self.reads += 1
            data = self.mem[addr:addr + size]
            if self.read_hook:
                index = self.read_hook(addr, size, beat)
                if index is not None:
                    assert 0 <= index < size // beat
                    data[index * beat:] = b"\xef\xbe\xad\xde" * ((size - index * beat) // 4)
                    data.append(index)
                    return SLVERR | HAS_ERR_BEAT, data
            return OKAY, data
        self.writes += 1
        resp = self.write_hook(addr, size) if self.write_hook else OKAY
        if resp == OKAY:
            strobes = payload[4 + size:]
            for i in range(size):
                if strobes[i // 8] & (1 << (i % 8)):
                    self.mem[addr + i] = payload[4 + i]
        return resp, b""

    def write(self, reg, value, mask=0xf):
        self.request(MMIO_WRITE, reg, mask, U32.pack(value))

    def read(self, reg):
        return U32.unpack(self.request(MMIO_READ, reg))[0]

    def wait_idle(self):
        self.drain = None
        for _ in range(5000):
            status = self.read(CTRL)
            if not status & BUSY:
                return status
            if status & ERROR and self.drain is None:
                self.drain = (self.reads, self.writes)
        raise TimeoutError("BUSY did not clear")
