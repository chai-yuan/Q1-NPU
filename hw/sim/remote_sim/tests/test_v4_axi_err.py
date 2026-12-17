"""Inject precise AXI faults that the allocation-based remote driver cannot select."""

from remote import CORE_ID, CTRL, DECERR, DONE, ERROR, OKAY, SLVERR, START, session, sim_path

RETIRED, ERR_CODE, LOAD_ACTIVE = 0x18, 0x1c, 0x24
RD_RESP, WR_RESP = 4, 8
CMD, SRC, DST = 0x1000, 0x8000, 0x20000
FINISH = 0xf


def load(addr, words, signal=False):
    # LD_VSP bank 0, one row. LOAD -> STORE uses push mask bit 2.
    return 0x801 | (signal << 9) | (addr << 32) | (1 << 96) | (words << 112)


def store(size, wait=False):
    return 0x7 | (wait << 4) | (DST << 32) | (1 << 96) | (size << 112)


def copy(size):
    return [load(SRC, size // 16, signal=True), store(size, wait=True)]


def submit(s, instructions, error=0, retired=0):
    stream = b"".join(i.to_bytes(16, "little") for i in [*instructions, FINISH])
    s.mem[CMD:CMD + len(stream)] = stream
    before = s.read(RETIRED)
    s.write(0x08, CMD)
    s.write(0x0c, len(stream) // 16)
    s.write(CTRL, START)
    status = s.wait_idle()
    code = s.read(ERR_CODE)
    delta = (s.read(RETIRED) - before) & 0xffffffff
    assert status == (ERROR if error else DONE) and code == error, (status, code, error)
    expected = retired if error else len(instructions) + 1
    assert delta == expected, f"retired {delta}, expected {expected}"
    s.write(CTRL, status)
    s.read_hook = s.write_hook = None


def recover(s):
    data = bytes(range(128))
    s.mem[SRC:SRC + 128] = data
    s.mem[DST:DST + 128] = bytes(128)
    submit(s, copy(128))
    assert s.mem[DST:DST + 128] == data


def check_load_beat(s, beat):
    # Seed VSP before faulting. DRAIN preserves SRAM, including the untouched suffix.
    s.mem[SRC:SRC + 256] = b"\x5a" * 256
    submit(s, [load(SRC, 16)])
    s.mem[SRC:SRC + 256] = b"\x33" * 256
    s.mem[DST:DST + 256] = b"\xa5" * 256
    good_words = None

    def fail_read(addr, size, width):
        nonlocal good_words
        if addr == SRC:
            assert size == 256
            index = beat if beat is not None else size // width - 1
            good_words = index * width // 16
            return index

    s.read_hook = fail_read
    before = s.read(LOAD_ACTIVE)
    submit(s, [load(SRC, 16)], RD_RESP)
    active = s.read(LOAD_ACTIVE) - before
    # One complete word may still be in the DMA pipeline on the bad beat.
    assert good_words is not None and good_words - 1 <= active <= good_words, (
        f"beat={beat}, loaded {active} words from {good_words} complete words"
    )
    submit(s, [store(256)])
    expected = b"\x33" * (16 * active) + b"\x5a" * (256 - 16 * active)
    assert s.mem[DST:DST + 256] == expected, "VSP prefix or protected suffix corrupted"


def check_read_drain(s):
    before = s.reads
    s.read_hook = lambda addr, size, width: 2 if addr == SRC else None
    submit(s, [load(SRC + i * 1024, 64) for i in range(4)], RD_RESP)
    # One fetch and two data ARs by the first BUSY|ERROR poll. With polling every
    # 16 cycles, the first 64-word burst cannot yet have drained after beat 2.
    assert s.drain and s.drain[0] - before >= 3, "missing outstanding read"
    recover(s)


def check_store_error(s, size, failed, resp):
    s.mem[SRC:SRC + size] = bytes((i * 29 + i // 512) & 255 for i in range(size))
    s.mem[DST:DST + size] = b"\xa5" * size
    before = s.writes

    def fail_write(addr, nbytes):
        index = s.writes - before - 1
        assert addr == DST + index * 512 and nbytes == 512
        return resp if index == failed else OKAY

    s.write_hook = fail_write
    submit(s, copy(size), WR_RESP, retired=1)  # Only LOAD may retire.
    seen = s.writes - before
    if failed + 1 == size // 512:
        assert seen == failed + 1
    else:
        # A later WLAST already reached memory while B responses were draining.
        assert s.drain and s.drain[1] - before > failed + 1
        assert seen < size // 512, "entire STORE issued after error"
    expected = s.mem[SRC:SRC + seen * 512] + b"\xa5" * (size - seen * 512)
    expected[failed * 512:(failed + 1) * 512] = b"\xa5" * 512
    assert s.mem[DST:DST + size] == expected, "wrong STORE data or burst boundary"
    recover(s)


def run_suite(binary, profile):
    arg = f"+ddr_profile={profile}"
    with session(binary, arg) as s:
        assert s.read(CORE_ID) == 0x51315634
        for beat in (1, 3, None):  # AXI64 high halves and the last beat on either bus.
            check_load_beat(s, beat)
        check_read_drain(s)
        for resp in (SLVERR, DECERR):
            check_store_error(s, 1024, 1, resp)
    # Delay B long enough to fill the four outstanding slots even on AXI64.
    with session(binary, arg, "+wr_b_latency=384") as s:
        for failed in (0, 1):
            check_store_error(s, 8192, failed, SLVERR)
    print(f"PASS v4 {profile} AXI beat injection, retirement and DRAIN")


if __name__ == "__main__":
    for profile in ("ideal", "ddr4_zu3eg"):
        run_suite(sim_path(), profile)
