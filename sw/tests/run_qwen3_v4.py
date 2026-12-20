"""Generate a small deterministic Q1_0 model for the end-to-end RTL regression."""

import random
import subprocess
import sys
import tempfile
from pathlib import Path
from struct import pack


def string(s):
    raw = s.encode()
    return pack("<Q", len(raw)) + raw


def write_model(path):
    # HD=128, GQA=2. The FFN fits Act1 at decode but spills at M=16.
    dim, ff, hd, vocab = 256, 1152, 128, 256
    metadata = {
        "general.architecture": pack("<I", 8) + string("qwen3"),
        "qwen3.attention.layer_norm_rms_epsilon": pack("<If", 6, 1e-6),
        "qwen3.rope.freq_base": pack("<If", 6, 10000),
    }
    for name, value in {
        "block_count": 1, "embedding_length": dim, "feed_forward_length": ff,
        "attention.head_count": 2, "attention.head_count_kv": 1,
        "attention.key_length": hd, "attention.value_length": hd, "context_length": 64,
    }.items():
        metadata["qwen3." + name] = pack("<II", 4, value)
    codes = [*range(33, 127), *range(161, 173), *range(174, 256)]
    codes.extend(range(256, 512 - len(codes)))
    metadata["tokenizer.ggml.tokens"] = pack("<IIQ", 9, 8, vocab) + b"".join(string(chr(i)) for i in codes)
    tensors = {
        "token_embd.weight": (dim, vocab), "output_norm.weight": (dim,),
        "blk.0.attn_norm.weight": (dim,), "blk.0.ffn_norm.weight": (dim,),
        "blk.0.attn_q_norm.weight": (hd,), "blk.0.attn_k_norm.weight": (hd,),
        "blk.0.attn_q.weight": (dim, dim), "blk.0.attn_k.weight": (dim, hd),
        "blk.0.attn_v.weight": (dim, hd), "blk.0.attn_output.weight": (dim, dim),
        "blk.0.ffn_gate.weight": (dim, ff), "blk.0.ffn_up.weight": (dim, ff),
        "blk.0.ffn_down.weight": (ff, dim),
    }
    rng = random.Random(2026)
    data = bytearray()
    with path.open("wb") as f:
        f.write(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
        for name, value in metadata.items():
            f.write(string(name) + value)
        for name, shape in tensors.items():
            f.write(string(name) + pack("<I", len(shape)) + pack("<" + "Q" * len(shape), *shape))
            f.write(pack("<IQ", 0 if len(shape) == 1 else 41, len(data)))
            if len(shape) == 1:
                for _ in range(shape[0]):
                    data.extend(pack("<f", rng.uniform(0.8, 1.2)))
            else:
                for _ in range(shape[0] * shape[1] // 128):
                    data.extend(pack("<e", rng.uniform(0.6, 1.0) / shape[0]**0.5))
                    data.extend(rng.getrandbits(128).to_bytes(16, "little"))
            data.extend(bytes(-len(data) % 32))
        f.write(bytes(-f.tell() % 32))
        f.write(data)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "qwen3-v4.gguf"
        write_model(model)
        runner = Path(__file__).with_name("run_remote_test.py")
        sys.exit(subprocess.call([sys.executable, runner, *sys.argv[1:], model]))
