#!/usr/bin/env python3
"""Unified serial & SSH control toolkit for FZ3B / Zynq Linux development boards.

Zero third-party dependencies (standard library + system ssh/scp).

Examples:
  # Serial (default: /dev/ttyUSB0 @ 115200, auto-login root/root)
  ./tools/board/boardctl.py probe
  ./tools/board/boardctl.py status
  ./tools/board/boardctl.py exec "uname -a"
  ./tools/board/boardctl.py push build/test_bin /root/test_bin
  ./tools/board/boardctl.py load-bit hw/fpga/fz3b/reports/latest/fz3b_probe.bit.bin

  # Inspect / configure Ethernet & install SSH public key over serial
  ./tools/board/boardctl.py net-info
  ./tools/board/boardctl.py net-config --dhcp
  ./tools/board/boardctl.py net-config --static 192.168.1.254/24 --gateway 192.168.1.1
  ./tools/board/boardctl.py setup-ssh-key

  # Switch to SSH once network is reachable
  ./tools/board/boardctl.py -t ssh --host 192.168.1.254 status
  ./tools/board/boardctl.py -t ssh --host 192.168.1.254 load-bit fz3b_v3.bit.bin
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import lzma
import os
import pathlib
import re
import select
import shlex
import subprocess
import sys
import termios
import time


# -----------------------------------------------------------------------------
# Transport abstraction
# -----------------------------------------------------------------------------
class BoardTransport:
    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def run(self, cmd: str, timeout: float = 30.0) -> tuple[int, str]:
        raise NotImplementedError

    def push(self, local_path: pathlib.Path, remote_path: str, compress: str = "gzip") -> None:
        raise NotImplementedError

    def pull(self, remote_path: str, local_path: pathlib.Path, compress: str = "gzip") -> None:
        raise NotImplementedError


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Pure-Python UART Serial Transport (termios + select, no pyserial required)
# -----------------------------------------------------------------------------
class SerialTransport(BoardTransport):
    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 115200,
        user: str = "root",
        password: str = "root",
        chunk_bytes: int = 3072,
        pace_block: int = 64,
        pace_delay: float = 0.0055,
    ):
        self.port = port
        self.baud = baud
        self.user = user
        self.password = password
        self.chunk_bytes = chunk_bytes
        self.pace_block = pace_block
        self.pace_delay = pace_delay
        self.fd: int | None = None

    def connect(self) -> None:
        fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(fd)
        # Raw 8N1, no flow control
        attrs[0] &= ~(
            termios.IGNBRK
            | termios.BRKINT
            | termios.PARMRK
            | termios.ISTRIP
            | termios.INLCR
            | termios.IGNCR
            | termios.ICRNL
            | termios.IXON
            | termios.IXOFF
            | termios.IXANY
        )
        attrs[1] &= ~termios.OPOST
        attrs[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS)
        attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] &= ~(
            termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN
        )
        baud_const = getattr(termios, f"B{self.baud}", None)
        if baud_const is None:
            os.close(fd)
            raise ValueError(f"Unsupported baud rate: {self.baud}")
        attrs[4] = baud_const
        attrs[5] = baud_const
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        termios.tcflush(fd, termios.TCIOFLUSH)
        self.fd = fd

        ok, text = self._ensure_login()
        if not ok:
            self.close()
            raise RuntimeError(
                f"Failed to reach shell prompt on {self.port} ({self.baud} 8N1).\n"
                f"Raw UART output:\n{text}"
            )

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            finally:
                self.fd = None

    def _write_paced(self, data: bytes) -> None:
        assert self.fd is not None
        pos = 0
        n = len(data)
        while pos < n:
            end = min(pos + self.pace_block, n)
            chunk = data[pos:end]
            while chunk:
                try:
                    written = os.write(self.fd, chunk)
                    chunk = chunk[written:]
                except BlockingIOError:
                    select.select([], [self.fd], [], 0.1)
            pos = end
            if pos < n and self.pace_delay > 0:
                time.sleep(self.pace_delay)

    def _read_until(
        self, patterns: list[tuple[str, str]], timeout: float = 5.0
    ) -> tuple[str | None, str]:
        assert self.fd is not None
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rem = max(0.02, deadline - time.monotonic())
            r, _, _ = select.select([self.fd], [], [], min(0.2, rem))
            if r:
                try:
                    chunk = os.read(self.fd, 4096)
                    if chunk:
                        buf.extend(chunk)
                        text = buf.decode("utf-8", errors="replace")
                        for name, pat in patterns:
                            if re.search(pat, text):
                                return name, text
                except BlockingIOError:
                    pass
        return None, buf.decode("utf-8", errors="replace")

    def _drain(self, duration: float = 0.2) -> str:
        assert self.fd is not None
        buf = bytearray()
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(self.fd, 4096)
                    if chunk:
                        buf.extend(chunk)
                except BlockingIOError:
                    pass
        return buf.decode("utf-8", errors="replace")

    def _ensure_login(self) -> tuple[bool, str]:
        assert self.fd is not None
        self._drain(0.1)
        self._write_paced(b"\r\n")
        prompt_re = r"(?:[#\$]\s*$)"
        state, text = self._read_until(
            [
                ("prompt", prompt_re),
                ("login", r"login:\s*$"),
                ("password", r"Password:\s*$"),
            ],
            timeout=3.0,
        )
        if state == "login":
            self._write_paced((self.user + "\r\n").encode())
            state, text2 = self._read_until(
                [("password", r"Password:\s*$"), ("prompt", prompt_re)],
                timeout=5.0,
            )
            text += text2
        if state == "password":
            self._write_paced((self.password + "\r\n").encode())
            state, text2 = self._read_until(
                [("prompt", prompt_re), ("login", r"login:\s*$")],
                timeout=5.0,
            )
            text += text2
        if state != "prompt":
            self._write_paced(b"\r\n")
            state, text2 = self._read_until([("prompt", prompt_re)], timeout=2.5)
            text += text2
        return state == "prompt", text

    def run(self, cmd: str, timeout: float = 30.0) -> tuple[int, str]:
        assert self.fd is not None
        self._drain(0.15)
        tag = f"BC_{int(time.monotonic() * 1000000) % 10000000}"
        start_m = f"__B_{tag}__"
        end_m = f"__E_{tag}__"
        cmd_body = cmd.strip()
        # Use printf split so command echo never matches the literal start/end marker lines.
        # Multi-line scripts are wrapped in base64 so TTY echo/PS2 prompts never pollute stdout.
        if "\n" in cmd_body:
            b64_cmd = base64.b64encode(cmd_body.encode("utf-8")).decode("ascii")
            exec_part = f'eval "$(printf \'%s\' \'{b64_cmd}\' | base64 -d)"'
        else:
            sep = "" if cmd_body.endswith((";", "&")) else ";"
            exec_part = f"{{ {cmd_body}{sep} }}"
        wire_cmd = (
            f"printf '%s\\n' '{start_m}'; "
            f"{exec_part}; "
            f"printf '\\n%s:%d\\n' '{end_m}' $?\n"
        )
        self._write_paced(wire_cmd.encode("utf-8"))

        end_re = re.escape(end_m) + r":(\d+)"
        state, text = self._read_until([("done", end_re)], timeout=timeout)
        if state != "done":
            raise TimeoutError(
                f"Serial command timed out after {timeout:.1f}s: {cmd}\nPartial output:\n{text}"
            )

        rc = 0
        out_lines: list[str] = []
        capturing = False
        for line in text.splitlines():
            clean = line.rstrip("\r")
            stripped = clean.strip()
            if not capturing:
                if stripped == start_m:
                    capturing = True
                continue
            m = re.match(r"^" + re.escape(end_m) + r":(\d+)$", stripped)
            if m:
                rc = int(m.group(1))
                break
            out_lines.append(clean)

        # Strip single trailing empty line added by our '\n' before end_m
        if out_lines and out_lines[-1] == "":
            out_lines.pop()
        return rc, "\n".join(out_lines)

    def _resolve_remote_push_path(self, local_path: pathlib.Path, remote_path: str) -> str:
        """If remote_path ends with '/' or is an existing remote directory, append local filename."""
        if remote_path.endswith("/"):
            base = remote_path.rstrip("/")
            return f"{base}/{local_path.name}" if base else f"/{local_path.name}"
        rc, out = self.run(
            f"[ -d {shlex.quote(remote_path)} ] && echo __IS_DIR__ || echo __NOT_DIR__",
            timeout=10.0,
        )
        if rc == 0 and "__IS_DIR__" in out:
            return f"{remote_path}/{local_path.name}"
        return remote_path

    def push(self, local_path: pathlib.Path, remote_path: str, compress: str = "gzip") -> None:
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        remote_path = self._resolve_remote_push_path(local_path, remote_path)
        remote_dir = os.path.dirname(remote_path) or "."

        raw = local_path.read_bytes()
        local_sha = hashlib.sha256(raw).hexdigest()
        if compress == "xz":
            payload = lzma.compress(raw, preset=6)
        elif compress == "gzip":
            payload = gzip.compress(raw, compresslevel=9)
        else:
            payload = raw
        b64_text = base64.b64encode(payload).decode("ascii")
        total_b64 = len(b64_text)

        ratio = (100.0 * len(payload) / len(raw)) if raw else 100.0
        mode_str = f"{compress} ({len(payload)} B, {ratio:.1f}%)" if compress != "none" else "raw"
        print(
            f"[serial push] {local_path} ({len(raw)} B) -> {remote_path} "
            f"[{mode_str}, b64={total_b64} B]",
            file=sys.stderr,
        )

        tmp_b64 = f"/tmp/.boardctl_rx_{os.getpid()}.b64"
        rc, out = self.run(
            f"mkdir -p {shlex.quote(remote_dir)} && "
            f"[ ! -d {shlex.quote(remote_path)} ] && "
            f": > {shlex.quote(tmp_b64)}",
            timeout=10.0,
        )
        if rc != 0:
            raise RuntimeError(
                f"Failed to prepare remote target {remote_path} or temp file: {out}"
            )

        t0 = time.monotonic()
        sent = 0
        chunk_idx = 0
        echo_disabled = False
        upload_complete = False
        decode_ok = False
        try:
            rc_stty, _ = self.run("stty -echo", timeout=5.0)
            echo_disabled = (rc_stty == 0)
            while sent < total_b64:
                piece = b64_text[sent : sent + self.chunk_bytes]
                # Wrap at 76 chars so no TTY line exceeds canonical line buffer
                wrapped = "\n".join(piece[i : i + 76] for i in range(0, len(piece), 76))
                eof_tag = f"__EOF_{chunk_idx}__"
                ack_tag = f"__ACK_{chunk_idx}__"
                cmd = (
                    f"cat >> {shlex.quote(tmp_b64)} << '{eof_tag}'\n"
                    f"{wrapped}\n"
                    f"{eof_tag}\n"
                    f"printf '\\n%s\\n' '{ack_tag}'\n"
                )
                self._drain(0.01)
                self._write_paced(cmd.encode("ascii"))

                # Timeout scales generously with chunk size at configured baud
                chunk_timeout = max(5.0, (len(cmd) * 10.0 / max(self.baud, 9600)) * 5.0 + 3.0)
                st, resp = self._read_until(
                    [("ack", r"(?:^|\n)" + re.escape(ack_tag) + r"\r?(?:\n|$)")],
                    timeout=chunk_timeout,
                )
                if st != "ack":
                    raise TimeoutError(
                        f"Chunk {chunk_idx} ACK timeout ({sent}/{total_b64} B). "
                        f"Tail: {resp[-200:]!r}"
                    )

                sent += len(piece)
                chunk_idx += 1
                elapsed = max(0.001, time.monotonic() - t0)
                rate = sent / elapsed
                eta = (total_b64 - sent) / rate if rate > 0 else 0.0
                pct = (100.0 * sent / total_b64) if total_b64 else 100.0
                print(
                    f"\r  progress: {pct:5.1f}% ({sent}/{total_b64} b64 B, "
                    f"{rate/1024:.1f} KiB/s, ETA {eta:.0f}s)   ",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
            upload_complete = True
            print("", file=sys.stderr)
            if echo_disabled:
                self.run("stty echo", timeout=5.0)
                echo_disabled = False

            if compress == "xz":
                decode_cmd = f"base64 -d {shlex.quote(tmp_b64)} | xz -dc > {shlex.quote(remote_path)}"
            elif compress == "gzip":
                decode_cmd = f"base64 -d {shlex.quote(tmp_b64)} | gzip -dc > {shlex.quote(remote_path)}"
            else:
                decode_cmd = f"base64 -d {shlex.quote(tmp_b64)} > {shlex.quote(remote_path)}"
            rc, out = self.run(
                f"{decode_cmd} && sha256sum {shlex.quote(remote_path)}",
                timeout=max(45.0, len(raw) / 50000.0 + 20.0),
            )
            if rc != 0:
                raise RuntimeError(
                    f"Remote decode/checksum failed (rc={rc}): {out}\n"
                    f"NOTE: Uploaded temp file preserved at {tmp_b64} on the board."
                )

            m = re.search(r"([0-9a-f]{64})", out)
            remote_sha = m.group(1) if m else ""
            if remote_sha != local_sha:
                raise RuntimeError(
                    f"SHA256 mismatch after serial push!\n"
                    f"  local : {local_sha}\n"
                    f"  remote: {remote_sha or out}\n"
                    f"NOTE: Uploaded temp file preserved at {tmp_b64} on the board."
                )
            decode_ok = True
            print(f"[serial push] verified sha256={local_sha[:16]}... OK", file=sys.stderr)
        finally:
            if echo_disabled:
                try:
                    self.run("stty echo", timeout=5.0)
                except Exception:
                    pass
            # Only remove tmp_b64 on success or aborted partial upload; preserve if full
            # payload arrived but decode/write failed so multi-minute transfers aren't lost.
            if decode_ok or not upload_complete:
                try:
                    self.run(f"rm -f {shlex.quote(tmp_b64)}", timeout=10.0)
                except Exception:
                    pass

    def pull(self, remote_path: str, local_path: pathlib.Path, compress: str = "gzip") -> None:
        rc, sha_out = self.run(f"sha256sum {shlex.quote(remote_path)}", timeout=15.0)
        if rc != 0:
            raise RuntimeError(f"Remote file unreadable: {sha_out}")
        m = re.search(r"([0-9a-f]{64})", sha_out)
        remote_sha = m.group(1) if m else ""

        if compress == "xz":
            src_cmd = f"xz -c {shlex.quote(remote_path)} | base64"
        elif compress == "gzip":
            src_cmd = f"gzip -c {shlex.quote(remote_path)} | base64"
        else:
            src_cmd = f"base64 {shlex.quote(remote_path)}"
        rc, b64_out = self.run(src_cmd, timeout=300.0)
        if rc != 0:
            raise RuntimeError(f"Remote pull failed (rc={rc}): {b64_out}")

        cleaned = re.sub(r"\s+", "", b64_out)
        payload = base64.b64decode(cleaned)
        if compress == "xz":
            raw = lzma.decompress(payload)
        elif compress == "gzip":
            raw = gzip.decompress(payload)
        else:
            raw = payload
        local_sha = hashlib.sha256(raw).hexdigest()
        if remote_sha and local_sha != remote_sha:
            raise RuntimeError(
                f"SHA256 mismatch after serial pull!\n"
                f"  remote: {remote_sha}\n"
                f"  local : {local_sha}"
            )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(raw)
        print(
            f"[serial pull] {remote_path} -> {local_path} "
            f"({len(raw)} B, sha256={local_sha[:16]}... OK)",
            file=sys.stderr,
        )


# -----------------------------------------------------------------------------
# SSH / SCP Transport (system ssh/scp, key-based recommended)
# -----------------------------------------------------------------------------
class SshTransport(BoardTransport):
    def __init__(
        self,
        host: str,
        user: str = "root",
        ssh_port: int = 22,
        identity: str | None = None,
    ):
        if not host:
            raise ValueError("SSH transport requires --host (or BOARD_HOST env var)")
        self.host = host
        self.user = user
        self.ssh_port = ssh_port
        self.identity = identity

    def _base_opts(self, for_scp: bool = False) -> list[str]:
        opts = [
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=5",
            "-o", "LogLevel=ERROR",
        ]
        if self.identity:
            opts += ["-i", self.identity]
        opts += ["-P" if for_scp else "-p", str(self.ssh_port)]
        return opts

    def run(self, cmd: str, timeout: float = 30.0) -> tuple[int, str]:
        argv = ["ssh", *self._base_opts(for_scp=False), f"{self.user}@{self.host}", cmd]
        proc = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        out = proc.stdout.rstrip("\n")
        if proc.returncode == 255 and "Permission denied" in out:
            out += (
                "\nHINT: SSH key auth failed. Run `boardctl.py -t serial setup-ssh-key` "
                "once over UART to install your public key for passwordless SSH."
            )
        return proc.returncode, out

    def push(self, local_path: pathlib.Path, remote_path: str, compress: str = "gzip") -> None:
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        if remote_path.endswith("/"):
            base = remote_path.rstrip("/")
            remote_path = f"{base}/{local_path.name}" if base else f"/{local_path.name}"
        else:
            rc_d, out_d = self.run(
                f"[ -d {shlex.quote(remote_path)} ] && echo __IS_DIR__ || echo __NOT_DIR__",
                timeout=10.0,
            )
            if rc_d == 0 and "__IS_DIR__" in out_d:
                remote_path = f"{remote_path}/{local_path.name}"
        local_sha = sha256_file(local_path)
        remote_dir = os.path.dirname(remote_path) or "."
        rc, out = self.run(f"mkdir -p {shlex.quote(remote_dir)}", timeout=10.0)
        if rc != 0:
            raise RuntimeError(f"Remote mkdir failed: {out}")

        argv = [
            "scp",
            *self._base_opts(for_scp=True),
            *(["-C"] if compress != "none" else []),
            str(local_path),
            f"{self.user}@{self.host}:{remote_path}",
        ]
        subprocess.run(argv, check=True)
        rc, out = self.run(f"sha256sum {shlex.quote(remote_path)}", timeout=15.0)
        m = re.search(r"([0-9a-f]{64})", out)
        remote_sha = m.group(1) if m else ""
        if rc != 0 or remote_sha != local_sha:
            raise RuntimeError(f"SHA256 mismatch after scp: local={local_sha}, remote={out}")
        print(
            f"[ssh push] {local_path} -> {self.host}:{remote_path} "
            f"(sha256={local_sha[:16]}... OK)",
            file=sys.stderr,
        )

    def pull(self, remote_path: str, local_path: pathlib.Path, compress: str = "gzip") -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            "scp",
            *self._base_opts(for_scp=True),
            *(["-C"] if compress != "none" else []),
            f"{self.user}@{self.host}:{remote_path}",
            str(local_path),
        ]
        subprocess.run(argv, check=True)
        print(f"[ssh pull] {self.host}:{remote_path} -> {local_path} OK", file=sys.stderr)


# -----------------------------------------------------------------------------
# High-level Board Operations
# -----------------------------------------------------------------------------
STATUS_SCRIPT = r"""
echo "=== Kernel & Uptime ==="
uname -a
uptime
echo "=== Network ==="
ip -br addr show 2>/dev/null || ifconfig -a | grep -E '^[a-z]|inet '
echo "=== CPU ==="
echo "online: $(cat /sys/devices/system/cpu/online 2>/dev/null)"
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
    [ -r "$f" ] && echo "  $(basename $(dirname $(dirname "$f"))): $(( $(cat "$f") / 1000 )) MHz"
done
echo "=== Thermals (ZU3EG SYSMON) ==="
if [ -d /sys/bus/iio/devices/iio:device0 ]; then
    python3 -c '
import pathlib
d = pathlib.Path("/sys/bus/iio/devices/iio:device0")
for label, pfx in [("PS", "in_temp0_ps_temp"), ("Remote", "in_temp1_remote_temp"), ("PL", "in_temp2_pl_temp")]:
    try:
        raw = float((d / f"{pfx}_raw").read_text())
        off = float((d / f"{pfx}_offset").read_text())
        sc  = float((d / f"{pfx}_scale").read_text())
        print(f"  {label:6s}: {(raw + off) * sc / 1000.0:.2f} C")
    except Exception:
        pass
' 2>/dev/null || true
fi
echo "=== FPGA & Driver ==="
echo "fpga0 state : $(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo N/A)"
echo "fpgadrv     : $(lsmod | grep -q '^fpgadrv ' && echo loaded || echo unloaded)"
echo "=== Memory ==="
free -h
"""


def cmd_probe(tr: BoardTransport, _args: argparse.Namespace) -> int:
    rc, out = tr.run("hostname && uname -r && cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || true", timeout=10.0)
    print(out)
    return rc


def cmd_exec(tr: BoardTransport, args: argparse.Namespace) -> int:
    rc, out = tr.run(args.command, timeout=args.timeout)
    if out:
        print(out)
    return rc


def cmd_status(tr: BoardTransport, _args: argparse.Namespace) -> int:
    rc, out = tr.run(STATUS_SCRIPT, timeout=20.0)
    print(out)
    return rc


def resolve_compress(args: argparse.Namespace) -> str:
    if getattr(args, "no_compress", False):
        return "none"
    return getattr(args, "compress", "gzip")


def cmd_push(tr: BoardTransport, args: argparse.Namespace) -> int:
    tr.push(pathlib.Path(args.local), args.remote, compress=resolve_compress(args))
    return 0


def cmd_pull(tr: BoardTransport, args: argparse.Namespace) -> int:
    tr.pull(args.remote, pathlib.Path(args.local), compress=resolve_compress(args))
    return 0


def cmd_load_bit(tr: BoardTransport, args: argparse.Namespace) -> int:
    local_bit = pathlib.Path(args.bitbin)
    if not local_bit.is_file():
        print(f"ERROR: file not found: {local_bit}", file=sys.stderr)
        return 1
    fw_name = args.name or local_bit.name
    remote_fw = f"/lib/firmware/{fw_name}"

    if not args.skip_upload:
        tr.push(local_bit, remote_fw, compress=resolve_compress(args))

    load_script = (
        f"rmmod fpgadrv 2>/dev/null || true; "
        f"echo 0 > /sys/class/fpga_manager/fpga0/flags && "
        f"echo {shlex.quote(fw_name)} > /sys/class/fpga_manager/fpga0/firmware && "
        f"echo -n 'fpga0 state: ' && cat /sys/class/fpga_manager/fpga0/state && "
        f"dmesg | tail -n 8"
    )
    rc, out = tr.run(load_script, timeout=30.0)
    print(out)
    return rc


def cmd_net_info(tr: BoardTransport, _args: argparse.Namespace) -> int:
    script = (
        "echo '=== ip -br addr ==='; ip -br addr; "
        "echo '=== ip route ==='; ip route; "
        "echo '=== nmcli connections ==='; nmcli c show 2>/dev/null || true; "
        "echo '=== edgeboard_eth0 ==='; cat /etc/NetworkManager/system-connections/edgeboard_eth0 2>/dev/null || true"
    )
    rc, out = tr.run(script, timeout=15.0)
    print(out)
    return rc


def cmd_net_config(tr: BoardTransport, args: argparse.Namespace) -> int:
    con = shlex.quote(args.connection)
    iface = shlex.quote(args.iface)
    if args.dhcp:
        cmds = [
            f"nmcli c modify {con} ipv4.method auto ipv4.addresses '' ipv4.gateway '' ipv4.dns ''",
            f"nmcli c up {con} || true",
            "sleep 2",
            f"ip -br addr show {iface}",
            "ip route",
        ]
    elif args.static:
        mod = [f"nmcli c modify {con} ipv4.method manual ipv4.addresses {shlex.quote(args.static)}"]
        if args.gateway is not None:
            mod.append(f"nmcli c modify {con} ipv4.gateway {shlex.quote(args.gateway)}")
        if args.dns is not None:
            mod.append(f"nmcli c modify {con} ipv4.dns {shlex.quote(args.dns)}")
        cmds = mod + [
            f"nmcli c up {con}",
            f"ip -br addr show {iface}",
            "ip route",
        ]
    else:
        print("ERROR: specify either --dhcp or --static <ip/prefix>", file=sys.stderr)
        return 2

    rc, out = tr.run(" && ".join(cmds), timeout=25.0)
    print(out)
    return rc


def find_default_pubkey() -> pathlib.Path | None:
    ssh_dir = pathlib.Path.home() / ".ssh"
    for name in ("id_ed25519.pub", "id_rsa.pub", "id_ecdsa.pub"):
        p = ssh_dir / name
        if p.is_file():
            return p
    return None


def cmd_setup_ssh_key(tr: BoardTransport, args: argparse.Namespace) -> int:
    pub_path = pathlib.Path(args.pubkey) if args.pubkey else find_default_pubkey()
    if pub_path is None or not pub_path.is_file():
        print(
            "ERROR: No SSH public key found in ~/.ssh/.\n"
            "Generate one first with: ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519",
            file=sys.stderr,
        )
        return 1

    pub_line = pub_path.read_text(encoding="utf-8").strip()
    if not pub_line or "\n" in pub_line:
        print(f"ERROR: Invalid single-line public key in {pub_path}", file=sys.stderr)
        return 1

    q_key = shlex.quote(pub_line)
    script = (
        "mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
        "touch /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && "
        f"grep -qxF {q_key} /root/.ssh/authorized_keys || printf '%s\\n' {q_key} >> /root/.ssh/authorized_keys && "
        "sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config && "
        "(systemctl restart ssh || service ssh restart || true) && "
        "echo 'SSH key installed successfully.'"
    )
    rc, out = tr.run(script, timeout=20.0)
    print(out)
    return rc


# -----------------------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified UART serial & SSH control tool for FZ3B / Zynq boards."
    )
    ap.add_argument(
        "-t",
        "--transport",
        choices=("serial", "ssh"),
        default=os.environ.get("BOARD_TRANSPORT", "serial"),
        help="Transport backend (default: $BOARD_TRANSPORT or serial)",
    )
    # Serial options
    ap.add_argument(
        "--port",
        default=os.environ.get("BOARD_PORT", "/dev/ttyUSB0"),
        help="UART device path (default: /dev/ttyUSB0)",
    )
    ap.add_argument(
        "--baud",
        type=int,
        default=int(os.environ.get("BOARD_BAUD", "115200")),
        help="UART baud rate (default: 115200)",
    )
    # SSH options
    ap.add_argument(
        "--host",
        default=os.environ.get("BOARD_HOST", ""),
        help="Board IP/hostname for SSH transport (or $BOARD_HOST)",
    )
    ap.add_argument(
        "--ssh-port",
        type=int,
        default=int(os.environ.get("BOARD_SSH_PORT", "22")),
        help="SSH TCP port (default: 22)",
    )
    ap.add_argument(
        "-i",
        "--identity",
        default=os.environ.get("BOARD_SSH_KEY", ""),
        help="SSH private key path",
    )
    ap.add_argument(
        "--user",
        default=os.environ.get("BOARD_USER", "root"),
        help="Login username (default: root)",
    )
    ap.add_argument(
        "--password",
        default=os.environ.get("BOARD_PASS", "root"),
        help="Serial login password (default: root)",
    )

    sub = ap.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("probe", help="Check connectivity, kernel, and fpga0 state")
    sub.add_parser("status", help="Show board thermals, CPU freq, memory, IP, and FPGA state")

    p_exec = sub.add_parser("exec", help="Execute a shell command on the board")
    p_exec.add_argument("command", help="Shell command string")
    p_exec.add_argument("--timeout", type=float, default=30.0)

    p_push = sub.add_parser("push", help="Upload a file to the board with SHA256 verification")
    p_push.add_argument("local", help="Local file path")
    p_push.add_argument("remote", help="Remote destination path")
    p_push.add_argument("--compress", choices=("gzip", "xz", "none"), default="gzip")
    p_push.add_argument("--no-compress", action="store_true", help="Alias for --compress none")

    p_pull = sub.add_parser("pull", help="Download a file from the board with SHA256 verification")
    p_pull.add_argument("remote", help="Remote file path")
    p_pull.add_argument("local", help="Local destination path")
    p_pull.add_argument("--compress", choices=("gzip", "xz", "none"), default="gzip")
    p_pull.add_argument("--no-compress", action="store_true", help="Alias for --compress none")

    p_load = sub.add_parser(
        "load-bit",
        help="Upload .bit.bin to /lib/firmware and hot-load via fpga_manager",
    )
    p_load.add_argument("bitbin", help="Local .bit.bin path (or name if --skip-upload)")
    p_load.add_argument("--name", default="", help="Override firmware filename in /lib/firmware")
    p_load.add_argument("--skip-upload", action="store_true", help="Use file already in /lib/firmware")
    p_load.add_argument("--compress", choices=("gzip", "xz", "none"), default="gzip")
    p_load.add_argument("--no-compress", action="store_true", help="Alias for --compress none")

    sub.add_parser("net-info", help="Inspect eth0 IP, routes, and NetworkManager config")

    p_net = sub.add_parser("net-config", help="Configure edgeboard_eth0 as DHCP or static IP")
    p_net.add_argument("--connection", default="edgeboard_eth0")
    p_net.add_argument("--iface", default="eth0")
    p_net.add_argument("--dhcp", action="store_true", help="Switch to DHCP (auto)")
    p_net.add_argument("--static", default="", help="Static IPv4 CIDR, e.g. 192.168.1.254/24")
    p_net.add_argument("--gateway", default=None, help="Static IPv4 gateway, e.g. 192.168.1.1")
    p_net.add_argument("--dns", default=None, help="DNS server, e.g. 114.114.114.114")

    p_key = sub.add_parser(
        "setup-ssh-key",
        help="Install host SSH public key into /root/.ssh/authorized_keys for passwordless SSH",
    )
    p_key.add_argument("pubkey", nargs="?", default="", help="Path to .pub file (auto-detected if omitted)")

    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if args.transport == "serial":
        tr: BoardTransport = SerialTransport(
            port=args.port,
            baud=args.baud,
            user=args.user,
            password=args.password,
        )
    else:
        tr = SshTransport(
            host=args.host,
            user=args.user,
            ssh_port=args.ssh_port,
            identity=args.identity or None,
        )

    dispatch = {
        "probe": cmd_probe,
        "status": cmd_status,
        "exec": cmd_exec,
        "push": cmd_push,
        "pull": cmd_pull,
        "load-bit": cmd_load_bit,
        "net-info": cmd_net_info,
        "net-config": cmd_net_config,
        "setup-ssh-key": cmd_setup_ssh_key,
    }

    tr.connect()
    try:
        return dispatch[args.subcmd](tr, args)
    finally:
        tr.close()


if __name__ == "__main__":
    sys.exit(main())
