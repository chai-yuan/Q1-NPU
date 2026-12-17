"""Direct MMIO byte enables (v2/v3) and MMIO during DMA (v3)."""

import sys

from remote import BUSY, CORE_ID, CTRL, DONE, RESET, START, session, sim_path


def check_reset_during_dma(s):
    # LOAD eight INT8 rows, followed by FINISH. Wait for a data AR after fetch.
    load = 0x1 | (1 << 8) | (1 << 12) | (8 << 24) | (1 << 32) | (8 << 48) | (0x3000 << 64)
    s.mem[0x1000:0x1020] = load.to_bytes(16, "little") + (0xf).to_bytes(16, "little")
    s.write(0x08, 0x1000)
    s.write(0x0c, 2)
    s.write(CTRL, START)
    for _ in range(32):
        assert s.read(CTRL) & BUSY
        if s.reads >= 2:
            break
    assert s.reads >= 2, "no data DMA before reset"
    s.write(CTRL, RESET)
    assert s.wait_idle() == 0 and s.read(0x1c) == 0
    s.write(0x08, 0x1000)
    s.write(0x0c, 2)
    s.write(CTRL, START)
    assert s.wait_idle() == DONE and s.read(0x18) == 2


if __name__ == "__main__":
    hw = sys.argv[2]
    with session(sim_path()) as sim:
        assert sim.read(CORE_ID) == {"v2": 0x424E4E32, "v3": 0x51315633}[hw]
        sim.write(0x08, 0x11223344)
        sim.write(0x08, 0xAABBCCDD, mask=0b0101)
        assert sim.read(0x08) == 0x11BB33DD
        if hw == "v3":
            check_reset_during_dma(sim)
    print(f"PASS {hw} remote MMIO")
