"""
sw/model/qwen3/gguf_spec.py —— Qwen3 模型的合法 GGUF v3 结构声明。

说明：
1. 本文件仅声明合法 Qwen3 GGUF 的元数据键与张量结构（活文档 + 随机合法模型构造输入），
   不包含任何校验逻辑；唯一合法性判据为 C 侧 q1-infer --check。
2. GGUF 维度约定：dims[0] 为最快变化维（线性层权重为 [in_features, out_features]）。
3. 线性层支持全栈 7 种权重格式：F32 / F16 / BF16 / Q8_0 / Q4_0 / MXFP4 / Q1_0，
   允许逐层混用；Norm 权重支持 F32 / F16 / BF16；
   若省略 output.weight，推理侧自动与 token_embd.weight 共享词表权重（tied embeddings）。
"""

from __future__ import annotations

from typing import Any, Dict, List

SPEC_VERSION = "qwen3-gguf-v1"
ARCH = "qwen3"
DESCRIPTION = (
    "Qwen3 decoder-only Transformer (RMSNorm + QK-Norm + RoPE + GQA + SwiGLU).\n"
    "Verify exported GGUF with: q1-infer-soft MODEL.gguf --check"
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "n_layers": 2,             # 1..128
    "hidden_size": 128,        # == n_heads * head_dim
    "ffn_size": 256,           # SwiGLU intermediate dim
    "n_heads": 2,              # 1..256
    "n_kv_heads": 2,           # divides n_heads
    "head_dim": 64,            # even, 2..256 (hw/v4 fused path uses 128)
    "vocab_size": 320,         # >= 260 recommended for full byte-level BPE coverage
    "context_length": 256,     # training context length
    "rms_eps": 1e-6,           # > 0
    "rope_freq_base": 1000000.0,
    "weight_fmt": "Q1_0",      # F32 | F16 | BF16 | Q8_0 | Q4_0 | MXFP4 | Q1_0
    "emb_fmt": "BF16",         # any supported format
    "lm_head_fmt": "Q1_0",     # used only when tied_embeddings=False
    "norm_fmt": "F32",         # F32 | F16 | BF16
    "tied_embeddings": True,   # True => omit output.weight
    "alignment": 32,           # power of 2 in [1, 4096]
}


def _gpt2_byte_unicode_vocab(vocab_size: int) -> tuple[List[str], List[int], int, int]:
    """构造包含完整 256 字节级 BPE token 与常见特殊 token 的合法词表。"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_ch = {b: chr(c) for b, c in zip(bs, cs)}

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tokens: List[str] = []
    token_types: List[int] = []

    for sp in specials:
        if len(tokens) < vocab_size:
            tokens.append(sp)
            token_types.append(3)  # special token

    for b in range(256):
        if len(tokens) < vocab_size:
            tokens.append(byte_to_ch[b])
            token_types.append(1)  # normal token

    extra_idx = 0
    while len(tokens) < vocab_size:
        tokens.append(f"<tok_{extra_idx}>")
        token_types.append(1)
        extra_idx += 1

    bos_id = 0
    eos_id = 0
    return tokens, token_types, bos_id, eos_id


def build_spec(cfg: Dict[str, Any]) -> Dict[str, Any]:
    n_layers = int(cfg["n_layers"])
    hidden = int(cfg["hidden_size"])
    ffn = int(cfg["ffn_size"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    ctx_len = int(cfg["context_length"])
    rms_eps = float(cfg["rms_eps"])
    rope_base = float(cfg["rope_freq_base"])
    weight_fmt = str(cfg["weight_fmt"]).upper()
    emb_fmt = str(cfg["emb_fmt"]).upper()
    lm_head_fmt = str(cfg["lm_head_fmt"]).upper()
    norm_fmt = str(cfg["norm_fmt"]).upper()
    tied = bool(cfg["tied_embeddings"])
    alignment = int(cfg["alignment"])

    kv_dim = n_kv_heads * head_dim
    tokens, token_types, bos_id, eos_id = _gpt2_byte_unicode_vocab(vocab_size)

    metadata: List[Dict[str, Any]] = [
        {"key": "general.architecture", "type": "str", "value": ARCH, "required": True,
         "doc": "必须为 'qwen3'"},
        {"key": "general.alignment", "type": "u32", "value": alignment, "required": False,
         "doc": "张量数据区字节对齐（2 的幂，默认 32）"},
        {"key": "qwen3.block_count", "type": "u32", "value": n_layers, "required": True,
         "doc": "Transformer 层数（1..128）"},
        {"key": "qwen3.embedding_length", "type": "u32", "value": hidden, "required": True,
         "doc": "隐藏维度 hidden_size，须等于 head_count * key_length"},
        {"key": "qwen3.feed_forward_length", "type": "u32", "value": ffn, "required": True,
         "doc": "SwiGLU FFN 中间维度"},
        {"key": "qwen3.attention.head_count", "type": "u32", "value": n_heads, "required": True,
         "doc": "Query 头数（1..256）"},
        {"key": "qwen3.attention.head_count_kv", "type": "u32", "value": n_kv_heads, "required": True,
         "doc": "KV 头数，须整除 head_count"},
        {"key": "qwen3.attention.key_length", "type": "u32", "value": head_dim, "required": True,
         "doc": "单头维度 head_dim（偶数，2..256）"},
        {"key": "qwen3.attention.value_length", "type": "u32", "value": head_dim, "required": True,
         "doc": "须等于 key_length"},
        {"key": "qwen3.context_length", "type": "u32", "value": ctx_len, "required": True,
         "doc": "最大训练上下文长度"},
        {"key": "qwen3.attention.layer_norm_rms_epsilon", "type": "f32", "value": rms_eps, "required": True,
         "doc": "RMSNorm epsilon（> 0）"},
        {"key": "qwen3.rope.freq_base", "type": "f32", "value": rope_base, "required": True,
         "doc": "RoPE 基频 theta（> 0）"},
        {"key": "tokenizer.ggml.tokens", "type": "array[str]", "value": tokens, "required": True,
         "doc": "词表字符串数组（长度须与 vocab_size 匹配）"},
        {"key": "tokenizer.ggml.merges", "type": "array[str]", "value": [], "required": False,
         "doc": "BPE merge 规则列表（可为空）"},
        {"key": "tokenizer.ggml.token_type", "type": "array[u32]", "value": token_types, "required": False,
         "doc": "token 类型（1=普通，3/4=特殊控制符）"},
        {"key": "tokenizer.ggml.bos_token_id", "type": "u32", "value": bos_id, "required": False,
         "doc": "BOS token ID"},
        {"key": "tokenizer.ggml.eos_token_id", "type": "u32", "value": eos_id, "required": False,
         "doc": "EOS token ID"},
    ]

    tensors: List[Dict[str, Any]] = [
        {"name": "token_embd.weight", "dims": [hidden, vocab_size], "fmt": emb_fmt, "init": "rand",
         "doc": "词嵌入矩阵 [hidden_size, vocab_size]"},
    ]
    if not tied:
        tensors.append(
            {"name": "output.weight", "dims": [hidden, vocab_size], "fmt": lm_head_fmt, "init": "rand",
             "doc": "独立输出头 [hidden_size, vocab_size]（省略时自动与 token_embd 共享）"}
        )

    tensors.append(
        {"name": "output_norm.weight", "dims": [hidden], "fmt": norm_fmt, "init": "norm_w",
         "doc": "最终 RMSNorm 权重 [hidden_size]"}
    )

    for l in range(n_layers):
        p = f"blk.{l}"
        tensors.extend([
            {"name": f"{p}.attn_norm.weight", "dims": [hidden], "fmt": norm_fmt, "init": "norm_w",
             "doc": "Attention 前 RMSNorm"},
            {"name": f"{p}.ffn_norm.weight", "dims": [hidden], "fmt": norm_fmt, "init": "norm_w",
             "doc": "FFN 前 RMSNorm"},
            {"name": f"{p}.attn_q_norm.weight", "dims": [head_dim], "fmt": norm_fmt, "init": "norm_w",
             "doc": "Q Head RMSNorm"},
            {"name": f"{p}.attn_k_norm.weight", "dims": [head_dim], "fmt": norm_fmt, "init": "norm_w",
             "doc": "K Head RMSNorm"},
            {"name": f"{p}.attn_q.weight", "dims": [hidden, hidden], "fmt": weight_fmt, "init": "rand",
             "doc": "Q 投影 [in=hidden, out=hidden]"},
            {"name": f"{p}.attn_k.weight", "dims": [hidden, kv_dim], "fmt": weight_fmt, "init": "rand",
             "doc": "K 投影 [in=hidden, out=kv_dim]"},
            {"name": f"{p}.attn_v.weight", "dims": [hidden, kv_dim], "fmt": weight_fmt, "init": "rand",
             "doc": "V 投影 [in=hidden, out=kv_dim]"},
            {"name": f"{p}.attn_output.weight", "dims": [hidden, hidden], "fmt": weight_fmt, "init": "rand",
             "doc": "O 投影 [in=hidden, out=hidden]"},
            {"name": f"{p}.ffn_gate.weight", "dims": [hidden, ffn], "fmt": weight_fmt, "init": "rand",
             "doc": "SwiGLU Gate [in=hidden, out=ffn]"},
            {"name": f"{p}.ffn_up.weight", "dims": [hidden, ffn], "fmt": weight_fmt, "init": "rand",
             "doc": "SwiGLU Up [in=hidden, out=ffn]"},
            {"name": f"{p}.ffn_down.weight", "dims": [ffn, hidden], "fmt": weight_fmt, "init": "rand",
             "doc": "SwiGLU Down [in=ffn, out=hidden]"},
        ])

    return {
        "arch": ARCH,
        "spec_version": SPEC_VERSION,
        "alignment": alignment,
        "metadata": metadata,
        "tensors": tensors,
    }
