#!/usr/bin/env python3
"""Convert a Xilinx Vivado .bit file into a Linux fpga_manager .bit.bin image.

Matches `bootgen -arch zynqmp -process_bitstream bin`:
1. Parses and strips the Xilinx .bit TLV header (fields a/b/c/d/e).
2. Verifies 32-bit word alignment and presence of the Xilinx sync word (0xAA995566).
3. Performs 32-bit byte-swapping on every 4-byte word for Zynq / ZynqMP PCAP/CSU DMA.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

SYNC_WORD_BE = b"\xaa\x99\x55\x66"
SYNC_WORD_LE = b"\x66\x55\x99\xaa"


def parse_bit_header(data: bytes) -> tuple[dict[str, str], bytes]:
    if len(data) < 16:
        raise ValueError("Input file too short to be a valid Xilinx .bit file")

    pos = 0
    # Field 1: 2-byte length + header magic (usually 9 bytes: 0f f0 ... 00)
    (hdr_len,) = struct.unpack_from(">H", data, pos)
    pos += 2 + hdr_len
    if pos + 2 > len(data):
        raise ValueError("Truncated .bit file after field 1")

    # Field 2: 2-byte length (1) + 'a'
    (f2_len,) = struct.unpack_from(">H", data, pos)
    pos += 2
    if f2_len != 1 or pos >= len(data):
        raise ValueError(f"Unexpected field 2 length in .bit header: {f2_len}")

    meta: dict[str, str] = {}
    key_names = {
        "a": "design",
        "b": "part",
        "c": "date",
        "d": "time",
    }

    while pos < len(data):
        key = chr(data[pos])
        pos += 1
        if key in key_names:
            if pos + 2 > len(data):
                raise ValueError(f"Truncated TLV field '{key}'")
            (length,) = struct.unpack_from(">H", data, pos)
            pos += 2
            if pos + length > len(data):
                raise ValueError(f"Field '{key}' length {length} exceeds file size")
            val = data[pos : pos + length].rstrip(b"\x00").decode("ascii", errors="replace")
            meta[key_names[key]] = val
            pos += length
        elif key == "e":
            if pos + 4 > len(data):
                raise ValueError("Truncated payload length field 'e'")
            (payload_len,) = struct.unpack_from(">I", data, pos)
            pos += 4
            if pos + payload_len > len(data):
                raise ValueError(
                    f"Declared payload length {payload_len} exceeds remaining bytes {len(data) - pos}"
                )
            payload = data[pos : pos + payload_len]
            return meta, payload
        else:
            raise ValueError(f"Unknown .bit TLV key 0x{ord(key):02x} at offset {pos - 1}")

    raise ValueError("Missing bitstream payload field 'e' in .bit file")


def swap_words_32(payload: bytes) -> bytes:
    if len(payload) % 4 != 0:
        raise ValueError(f"Bitstream payload size {len(payload)} is not 4-byte aligned")
    out = bytearray(len(payload))
    out[0::4] = payload[3::4]
    out[1::4] = payload[2::4]
    out[2::4] = payload[1::4]
    out[3::4] = payload[0::4]
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Xilinx .bit to fpga_manager .bit.bin")
    ap.add_argument("input", type=pathlib.Path, help="Input Vivado .bit file")
    ap.add_argument("output", type=pathlib.Path, help="Output byte-swapped .bit.bin file")
    args = ap.parse_args()

    raw = args.input.read_bytes()
    meta, payload = parse_bit_header(raw)

    sync_off = payload.find(SYNC_WORD_BE, 0, 512)
    if sync_off < 0:
        raise ValueError("Xilinx sync word 0xAA995566 not found in first 512 bytes of payload")

    swapped = swap_words_32(payload)
    if swapped[sync_off : sync_off + 4] != SYNC_WORD_LE:
        raise RuntimeError("Internal verification failed: byte-swapped sync word mismatch")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(swapped)

    print(
        f"Converted {args.input.name} -> {args.output.name} "
        f"({len(swapped)} bytes, sync@0x{sync_off:x})"
    )
    for k in ("design", "part", "date", "time"):
        if k in meta:
            print(f"  {k:6s}: {meta[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
