#!/usr/bin/env python3
"""Launch Verilator remote_sim and run a target command against it."""

import os
import shlex
import socket
import subprocess
import sys
import time


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.02)
    raise RuntimeError(f"Timed out waiting for simulator on 127.0.0.1:{port}")


def main() -> int:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} SIM_BIN CMD [ARGS...]", file=sys.stderr)
        return 1

    sim_bin = sys.argv[1]
    cmd = sys.argv[2:]
    port = pick_free_port()

    extra_sim_args = shlex.split(os.environ.get("Q1_SIM_ARGS", ""))
    sim = subprocess.Popen(
        [sim_bin, "--port", str(port), "--no-probes", *extra_sim_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Note: connecting in wait_port would consume single-client accept(), so sleep briefly instead
        time.sleep(0.15)
        if sim.poll() is not None:
            print(sim.stdout.read(), file=sys.stderr)
            return 1

        env = os.environ.copy()
        env["Q1_REMOTE_ADDR"] = f"127.0.0.1:{port}"
        env.setdefault("Q1_BACKEND", "remote")
        rc = subprocess.call(cmd, env=env)
        sim.wait(timeout=15)
        sim_out = sim.stdout.read() if sim.stdout else ""
        for line in sim_out.splitlines():
            if line.startswith("bnn_sim_data_memory:") or line.startswith("  "):
                print(line)
        return rc if rc != 0 else sim.returncode
    finally:
        if sim.poll() is None:
            sim.kill()
            sim.wait()


if __name__ == "__main__":
    sys.exit(main())
