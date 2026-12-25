"""
sw/model/mae/gguf_spec.py —— ViT MAE 模型的合法 GGUF v3 结构声明。

说明：
1. 本文件仅声明合法 MAE GGUF 的元数据键与张量结构（活文档 + 随机合法模型构造输入），
   不包含任何校验逻辑；唯一合法性判据为 C 侧 q1-infer --check。
2. GGUF 维度约定：dims[0] 为最快变化维（线性层权重为 [in_features, out_features]）。
3. patch_embed.weight 的 dims[0] 可为未填充的 patch_dim (= 3 * patch_size^2)（浮点格式），
   或按 128 对齐填充后的 align_up(patch_dim, 128)（量化格式如 Q1_0 推荐填充）。
"""

from __future__ import annotations

from typing import Any, Dict, List

SPEC_VERSION = "mae-gguf-v1"
ARCH = "mae"
DESCRIPTION = (
    "Vision Transformer Masked Autoencoder (Encoder + Decoder + optional pred_hidden).\n"
    "Verify exported GGUF with: q1-infer-soft MODEL.gguf --check"
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "img_size": 64,              # divisible by patch_size
    "patch_size": 8,             # patch_dim = 3 * 8 * 8 = 192
    "in_chans": 3,               # must be 3 (RGB)
    "enc_dim": 128,              # divisible by 4 and enc_heads
    "enc_layers": 1,             # 1..64
    "enc_heads": 4,              # 1..64
    "enc_ffn_dim": 256,
    "dec_dim": 128,              # divisible by 4 and dec_heads
    "dec_layers": 1,             # 1..64
    "dec_heads": 4,              # 1..64
    "dec_ffn_dim": 256,
    "pred_hidden_dim": 128,      # 0 to omit pred_hidden.{fc,norm}
    "qk_norm": True,             # True => include attn_{q,k}_norm.{weight,bias}
    "layer_norm_eps": 1e-6,
    "default_mask_ratio": 0.5,
    "weight_fmt": "Q1_0",        # F32 | F16 | BF16 | Q8_0 | Q4_0 | MXFP4 | Q1_0
    "patch_embed_fmt": "F16",    # F32 | F16 | BF16 | Q8_0 | Q4_0 | MXFP4 | Q1_0
    "pred_fmt": "F16",           # F32 | F16 | BF16 | Q8_0 | Q4_0 | MXFP4 | Q1_0
    "norm_fmt": "F32",           # F32 | F16 | BF16
    "pad_patch_embed": False,    # True => pad patch_embed dims[0] to 128 multiple
    "alignment": 32,             # power of 2 in [1, 4096]
}


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def build_spec(cfg: Dict[str, Any]) -> Dict[str, Any]:
    img_size = int(cfg["img_size"])
    patch_size = int(cfg["patch_size"])
    in_chans = int(cfg["in_chans"])
    enc_dim = int(cfg["enc_dim"])
    enc_layers = int(cfg["enc_layers"])
    enc_heads = int(cfg["enc_heads"])
    enc_ffn = int(cfg["enc_ffn_dim"])
    dec_dim = int(cfg["dec_dim"])
    dec_layers = int(cfg["dec_layers"])
    dec_heads = int(cfg["dec_heads"])
    dec_ffn = int(cfg["dec_ffn_dim"])
    pred_hidden = int(cfg["pred_hidden_dim"])
    qk_norm = bool(cfg["qk_norm"])
    ln_eps = float(cfg["layer_norm_eps"])
    mask_ratio = float(cfg["default_mask_ratio"])

    weight_fmt = str(cfg["weight_fmt"]).upper()
    pe_fmt = str(cfg["patch_embed_fmt"]).upper()
    pred_fmt = str(cfg["pred_fmt"]).upper()
    norm_fmt = str(cfg["norm_fmt"]).upper()
    pad_pe = bool(cfg["pad_patch_embed"])
    alignment = int(cfg["alignment"])

    patch_dim = in_chans * patch_size * patch_size
    if pad_pe or pe_fmt in ("Q1_0", "Q4_0", "Q8_0", "MXFP4"):
        patch_dim_in = _align_up(patch_dim, 128)
    else:
        patch_dim_in = patch_dim

    metadata: List[Dict[str, Any]] = [
        {"key": "general.architecture", "type": "str", "value": ARCH, "required": True,
         "doc": "必须为 'mae'"},
        {"key": "general.alignment", "type": "u32", "value": alignment, "required": False,
         "doc": "张量数据区字节对齐（2 的幂，默认 32）"},
        {"key": "mae.img_size", "type": "u32", "value": img_size, "required": True,
         "doc": "输入/输出正方形边长，须整除 patch_size"},
        {"key": "mae.patch_size", "type": "u32", "value": patch_size, "required": True,
         "doc": "Patch 边长"},
        {"key": "mae.in_chans", "type": "u32", "value": in_chans, "required": True,
         "doc": "输入通道数（当前仅支持 3）"},
        {"key": "mae.enc_dim", "type": "u32", "value": enc_dim, "required": True,
         "doc": "Encoder 隐层维度（须为 4 的倍数且整除 enc_heads）"},
        {"key": "mae.enc_layers", "type": "u32", "value": enc_layers, "required": True,
         "doc": "Encoder 层数（1..64）"},
        {"key": "mae.enc_heads", "type": "u32", "value": enc_heads, "required": True,
         "doc": "Encoder 注意力头数（1..64）"},
        {"key": "mae.enc_ffn_dim", "type": "u32", "value": enc_ffn, "required": True,
         "doc": "Encoder FFN 中间维度"},
        {"key": "mae.dec_dim", "type": "u32", "value": dec_dim, "required": True,
         "doc": "Decoder 隐层维度（须为 4 的倍数且整除 dec_heads）"},
        {"key": "mae.dec_layers", "type": "u32", "value": dec_layers, "required": True,
         "doc": "Decoder 层数（1..64）"},
        {"key": "mae.dec_heads", "type": "u32", "value": dec_heads, "required": True,
         "doc": "Decoder 注意力头数（1..64）"},
        {"key": "mae.dec_ffn_dim", "type": "u32", "value": dec_ffn, "required": True,
         "doc": "Decoder FFN 中间维度"},
        {"key": "mae.pred_hidden_dim", "type": "u32", "value": pred_hidden, "required": False,
         "doc": "预测头隐层维度（0 表示无 pred_hidden 层）"},
        {"key": "mae.qk_norm", "type": "u32", "value": 1 if qk_norm else 0, "required": False,
         "doc": "是否启用 QK LayerNorm（1/0，默认 1）"},
        {"key": "mae.layer_norm_eps", "type": "f32", "value": ln_eps, "required": False,
         "doc": "LayerNorm epsilon（默认 1e-6）"},
        {"key": "mae.default_mask_ratio", "type": "f32", "value": mask_ratio, "required": False,
         "doc": "默认随机遮挡比例（默认 0.5）"},
    ]

    tensors: List[Dict[str, Any]] = [
        {"name": "patch_embed.weight", "dims": [patch_dim_in, enc_dim], "fmt": pe_fmt, "init": "rand",
         "doc": "Patch 投影 [patch_dim 或 align_up(patch_dim,128), enc_dim]"},
        {"name": "patch_embed.bias", "dims": [enc_dim], "fmt": norm_fmt, "init": "zero",
         "doc": "Patch 投影偏置"},
    ]

    def add_blocks(role: str, layers: int, dim: int, heads: int, ffn_dim: int) -> None:
        head_dim = dim // heads
        for i in range(layers):
            p = f"{role}.blk.{i}"
            tensors.extend([
                {"name": f"{p}.norm1.weight", "dims": [dim], "fmt": norm_fmt, "init": "norm_w",
                 "doc": f"{role} block norm1 weight"},
                {"name": f"{p}.norm1.bias", "dims": [dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} block norm1 bias"},
                {"name": f"{p}.attn_qkv.weight", "dims": [dim, 3 * dim], "fmt": weight_fmt, "init": "rand",
                 "doc": f"{role} QKV 投影 [dim, 3*dim]"},
                {"name": f"{p}.attn_qkv.bias", "dims": [3 * dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} QKV 偏置"},
            ])
            if qk_norm:
                tensors.extend([
                    {"name": f"{p}.attn_q_norm.weight", "dims": [head_dim], "fmt": norm_fmt, "init": "norm_w",
                     "doc": f"{role} Q LayerNorm weight"},
                    {"name": f"{p}.attn_q_norm.bias", "dims": [head_dim], "fmt": norm_fmt, "init": "zero",
                     "doc": f"{role} Q LayerNorm bias"},
                    {"name": f"{p}.attn_k_norm.weight", "dims": [head_dim], "fmt": norm_fmt, "init": "norm_w",
                     "doc": f"{role} K LayerNorm weight"},
                    {"name": f"{p}.attn_k_norm.bias", "dims": [head_dim], "fmt": norm_fmt, "init": "zero",
                     "doc": f"{role} K LayerNorm bias"},
                ])
            tensors.extend([
                {"name": f"{p}.attn_out.weight", "dims": [dim, dim], "fmt": weight_fmt, "init": "rand",
                 "doc": f"{role} Attention 输出投影 [dim, dim]"},
                {"name": f"{p}.attn_out.bias", "dims": [dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} Attention 输出偏置"},
                {"name": f"{p}.norm2.weight", "dims": [dim], "fmt": norm_fmt, "init": "norm_w",
                 "doc": f"{role} block norm2 weight"},
                {"name": f"{p}.norm2.bias", "dims": [dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} block norm2 bias"},
                {"name": f"{p}.ffn_up.weight", "dims": [dim, ffn_dim], "fmt": weight_fmt, "init": "rand",
                 "doc": f"{role} FFN Up [dim, ffn_dim]"},
                {"name": f"{p}.ffn_up.bias", "dims": [ffn_dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} FFN Up bias"},
                {"name": f"{p}.ffn_down.weight", "dims": [ffn_dim, dim], "fmt": weight_fmt, "init": "rand",
                 "doc": f"{role} FFN Down [ffn_dim, dim]"},
                {"name": f"{p}.ffn_down.bias", "dims": [dim], "fmt": norm_fmt, "init": "zero",
                 "doc": f"{role} FFN Down bias"},
            ])

    add_blocks("enc", enc_layers, enc_dim, enc_heads, enc_ffn)
    tensors.extend([
        {"name": "enc_norm.weight", "dims": [enc_dim], "fmt": norm_fmt, "init": "norm_w", "doc": "Encoder 最终 LayerNorm"},
        {"name": "enc_norm.bias", "dims": [enc_dim], "fmt": norm_fmt, "init": "zero", "doc": "Encoder 最终 LayerNorm bias"},
        {"name": "decoder_embed.weight", "dims": [enc_dim, dec_dim], "fmt": weight_fmt, "init": "rand",
         "doc": "Encoder -> Decoder 线性映射"},
        {"name": "decoder_embed.bias", "dims": [dec_dim], "fmt": norm_fmt, "init": "zero", "doc": "decoder_embed bias"},
        {"name": "mask_token", "dims": [dec_dim], "fmt": norm_fmt, "init": "rand", "doc": "可学习 mask token 向量"},
    ])
    add_blocks("dec", dec_layers, dec_dim, dec_heads, dec_ffn)
    tensors.extend([
        {"name": "dec_norm.weight", "dims": [dec_dim], "fmt": norm_fmt, "init": "norm_w", "doc": "Decoder 最终 LayerNorm"},
        {"name": "dec_norm.bias", "dims": [dec_dim], "fmt": norm_fmt, "init": "zero", "doc": "Decoder 最终 LayerNorm bias"},
    ])

    pred_in = dec_dim
    if pred_hidden > 0:
        tensors.extend([
            {"name": "pred_hidden.fc.weight", "dims": [dec_dim, pred_hidden], "fmt": weight_fmt, "init": "rand",
             "doc": "预测头隐藏层线性映射"},
            {"name": "pred_hidden.fc.bias", "dims": [pred_hidden], "fmt": norm_fmt, "init": "zero",
             "doc": "预测头隐藏层偏置"},
            {"name": "pred_hidden.norm.weight", "dims": [pred_hidden], "fmt": norm_fmt, "init": "norm_w",
             "doc": "预测头隐藏层 LayerNorm"},
            {"name": "pred_hidden.norm.bias", "dims": [pred_hidden], "fmt": norm_fmt, "init": "zero",
             "doc": "预测头隐藏层 LayerNorm bias"},
        ])
        pred_in = pred_hidden

    tensors.extend([
        {"name": "decoder_pred.weight", "dims": [pred_in, patch_dim], "fmt": pred_fmt, "init": "rand",
         "doc": "Patch 像素重建投影 [pred_in, patch_dim]"},
        {"name": "decoder_pred.bias", "dims": [patch_dim], "fmt": norm_fmt, "init": "zero",
         "doc": "Patch 像素重建偏置"},
    ])

    return {
        "arch": ARCH,
        "spec_version": SPEC_VERSION,
        "alignment": alignment,
        "metadata": metadata,
        "tensors": tensors,
    }
