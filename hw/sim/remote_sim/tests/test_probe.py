"""Check the simulated DDR timing model and shared-bus COPY using Q1-Probe."""

from remote import CORE_ID, CTRL, DONE, START, session, sim_path

READ, WRITE, COPY = 1, 2, 3
CYCLES, RD_FIRST_MIN, WR_B_MIN = 0x04, 0x40, 0x50


def transfer(s, mode, beats, burst, outstanding=1):
    s.write(0x0c, beats)
    s.write(0x08, mode | (burst << 8) | (outstanding << 16))
    s.write(CTRL, START)
    status = s.wait_idle()
    assert status == DONE, f"probe mode {mode} failed, status={status:#x}"
    s.write(CTRL, DONE)


def check_latency(binary):
    with session(binary, "+rd_latency=20", "+wr_b_latency=12", "+ddr_banks=1",
                 "+ddr_row_bytes=4096", "+ddr_row_miss_penalty=15") as s:
        assert s.read(CORE_ID) == 0x51315052
        s.write(0x24, 0x1000)
        s.write(0x28, 0x2000)
        # Two rows in one bank. The first access to each pays the miss penalty.
        for mode, reg, base in ((READ, RD_FIRST_MIN, 20), (WRITE, WR_B_MIN, 12)):
            for expected in (base + 15, base):
                transfer(s, mode, 16, 16)
                actual = s.read(reg)
                assert actual == expected, f"mode {mode} latency {actual}, expected {expected}"


def check_bandwidth(binary):
    cycles = {}
    for bw in (100, 50):
        with session(binary, f"+ddr_bw_pct={bw}", "+ddr_shared_bus=1") as s:
            s.write(0x24, 0x1000)
            transfer(s, READ, 128, 128)
            cycles[bw] = s.read(CYCLES)
    assert cycles[50] > 1.8 * cycles[100] > 0, cycles


def check_profile(binary):
    with session(binary, "+ddr_profile=ddr4_zu3eg", "+ddr_stats=1") as s:
        # Different 4 KiB split points force independent read and write bursts.
        src, dst, beats = 0x3f80, 0x7fa0, 160
        data = bytes((i * 71 + 13) & 255 for i in range(beats * 8))
        s.mem[src:src + len(data)] = data
        s.write(0x24, src)
        s.write(0x28, dst)
        transfer(s, COPY, beats, 32, 4)
        assert s.mem[dst:dst + len(data)] == data
        assert 22 <= s.read(RD_FIRST_MIN) < 0xffffffff
        assert 14 <= s.read(WR_B_MIN) < 0xffffffff
    assert "profile=ddr4_zu3eg" in s.output


if __name__ == "__main__":
    binary = sim_path()
    check_latency(binary)
    check_bandwidth(binary)
    check_profile(binary)
    print("PASS probe DDR row timing, bandwidth and cross-page COPY")
