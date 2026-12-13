#!/usr/bin/env python3
"""Pure-ViT Masked Autoencoder (MAE) with Q1_0 QAT (STE) for Q1-NPU.

Hardware-aligned design matching ``hw/v3/SPEC.md``:
  - Weight quantization: ``Q1_0`` (``G = 128`` bipolar ``{-1, +1}`` with per-group
    ``scale = mean(|w|)``, straight-through estimator matching ``qwen3_torch.py``).
  - Optional activation quantization: ``Q8_G128`` (``[-127, +127]`` per-128 group
    symmetric dynamic quantization matching ``hw/v3`` ``W1A8``).
  - Per-channel ``bias=True`` retained on linear layers (natively supported by
    ``hw/v3`` ``Aux SRAM`` + streaming ``Epilogue``).
  - Default ``patch_size = 16`` gives ``patch_dim = 3 * 16 * 16 = 768 = 6 * 128``,
    naturally 128-aligned with zero padding overhead.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 128


def fake_q1_0(weight: torch.Tensor) -> torch.Tensor:
    """Straight-through Q1_0 fake quantization (group size 128 along last dim).

    If ``in_features`` is not divisible by 128 (e.g. ``patch_size=8`` -> 192),
    zero-pads the last dimension to a multiple of 128 before grouping, matching
    ``hw/v3`` ``Load`` zero-padding behavior.
    """
    out_f, in_f = weight.shape
    pad = (GROUP - (in_f % GROUP)) % GROUP
    if pad:
        w_pad = F.pad(weight, (0, pad))
    else:
        w_pad = weight

    w_g = w_pad.view(out_f, -1, GROUP)
    scale = w_g.float().abs().mean(dim=-1, keepdim=True).to(weight.dtype)
    q = torch.where(w_g >= 0, scale, -scale).view(out_f, -1)
    if pad:
        q = q[:, :in_f]
    return weight + (q - weight).detach()


def fake_q8_g128(x: torch.Tensor) -> torch.Tensor:
    """Straight-through Q8_G128 symmetric dynamic activation quantization.

    Matches ``hw/v3/SPEC.md §4.2``: per 128-element group along the last
    dimension, quantize to ``[-127, +127]`` with ``scale = max(|x|) / 127.0``.
    """
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    pad = (GROUP - (last_dim % GROUP)) % GROUP
    if pad:
        x_pad = F.pad(x, (0, pad))
    else:
        x_pad = x

    x_g = x_pad.view(*orig_shape[:-1], -1, GROUP)
    max_mag = x_g.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_mag / 127.0
    q_int = torch.round(x_g.float() / scale).clamp(-127.0, 127.0)
    q = (q_int * scale).to(x.dtype).view(*orig_shape[:-1], -1)
    if pad:
        q = q[..., :last_dim]
    return x + (q - x).detach()


class Q1Linear(nn.Linear):
    """Linear layer with optional Q1_0 weight QAT and Q8_G128 activation QAT."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qat: bool = True,
        act_quant: bool = False,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.qat = qat
        self.act_quant = act_quant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant:
            x = fake_q8_g128(x)
        w = fake_q1_0(self.weight) if self.qat else self.weight
        return F.linear(x, w, self.bias)


@dataclasses.dataclass
class MAEConfig:
    img_size: int = 128
    patch_size: int = 16
    in_chans: int = 3
    enc_dim: int = 256
    enc_layers: int = 4
    enc_heads: int = 4
    enc_ffn_dim: int = 1024
    dec_dim: int = 256
    dec_layers: int = 2
    dec_heads: int = 4
    dec_ffn_dim: int = 1024
    # Optional wider hidden projection right before decoder_pred (0 = disabled).
    # Useful for testing whether widening the sensitive reconstruction head
    # mitigates pure-Q1_0 quality degradation.
    pred_hidden_dim: int = 0
    mask_ratio: float = 0.75
    quant_mode: str = "q1_pure"  # "fp32" | "q1_body" | "q1_pure"
    act_quant: bool = False
    qk_norm: bool = True
    layer_norm_eps: float = 1e-6

    @property
    def grid_size(self) -> int:
        return self.img_size // self.patch_size

    @property
    def num_patches(self) -> int:
        g = self.grid_size
        return g * g

    @property
    def patch_dim(self) -> int:
        return self.in_chans * self.patch_size * self.patch_size

    def validate(self) -> None:
        if self.img_size % self.patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) must be divisible by patch_size ({self.patch_size})"
            )
        if self.enc_dim % self.enc_heads != 0:
            raise ValueError(
                f"enc_dim ({self.enc_dim}) must be divisible by enc_heads ({self.enc_heads})"
            )
        if self.dec_dim % self.dec_heads != 0:
            raise ValueError(
                f"dec_dim ({self.dec_dim}) must be divisible by dec_heads ({self.dec_heads})"
            )
        if self.quant_mode not in ("fp32", "q1_body", "q1_pure"):
            raise ValueError(f"Unsupported quant_mode: {self.quant_mode}")
        if not (0.0 <= self.mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in [0, 1), got {self.mask_ratio}")


def build_2d_sincos_pos_embed(dim: int, grid_size: int) -> torch.Tensor:
    """Return ``(1, grid_size*grid_size, dim)`` 2D sin-cos positional embedding."""
    if dim % 4 != 0:
        raise ValueError(f"2D sincos pos embed requires dim % 4 == 0, got {dim}")
    half = dim // 2
    omega = torch.arange(half // 2, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / (half / 2.0)))

    grid_y = torch.arange(grid_size, dtype=torch.float32)
    grid_x = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)

    out_y = torch.outer(yy, omega)
    out_x = torch.outer(xx, omega)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)


class ViTAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qat: bool,
        act_quant: bool,
        qk_norm: bool,
        eps: float,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.wqkv = Q1Linear(dim, dim * 3, bias=True, qat=qat, act_quant=act_quant)
        self.wo = Q1Linear(dim, dim, bias=True, qat=qat, act_quant=act_quant)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.wqkv(x).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(b, n, c)
        return self.wo(y)


class ViTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        qat: bool,
        act_quant: bool,
        qk_norm: bool,
        eps: float,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = ViTAttention(
            dim=dim,
            num_heads=num_heads,
            qat=qat,
            act_quant=act_quant,
            qk_norm=qk_norm,
            eps=eps,
        )
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = Q1Linear(dim, ffn_dim, bias=True, qat=qat, act_quant=act_quant)
        self.fc2 = Q1Linear(ffn_dim, dim, bias=True, qat=qat, act_quant=act_quant)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))
        return x


class Q1MAE(nn.Module):
    """Pure-ViT Masked Autoencoder for Q1-NPU Q1_0 QAT experiments."""

    def __init__(self, config: MAEConfig):
        super().__init__()
        config.validate()
        self.config = config

        body_qat = config.quant_mode in ("q1_body", "q1_pure")
        io_qat = config.quant_mode == "q1_pure"
        body_aq = config.act_quant and body_qat
        io_aq = config.act_quant and io_qat

        # Encoder
        self.patch_embed = Q1Linear(
            config.patch_dim, config.enc_dim, bias=True, qat=io_qat, act_quant=io_aq
        )
        self.enc_blocks = nn.ModuleList(
            [
                ViTBlock(
                    dim=config.enc_dim,
                    num_heads=config.enc_heads,
                    ffn_dim=config.enc_ffn_dim,
                    qat=body_qat,
                    act_quant=body_aq,
                    qk_norm=config.qk_norm,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.enc_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(config.enc_dim, eps=config.layer_norm_eps)

        # Decoder
        self.decoder_embed = Q1Linear(
            config.enc_dim, config.dec_dim, bias=True, qat=body_qat, act_quant=body_aq
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.dec_dim))
        self.dec_blocks = nn.ModuleList(
            [
                ViTBlock(
                    dim=config.dec_dim,
                    num_heads=config.dec_heads,
                    ffn_dim=config.dec_ffn_dim,
                    qat=body_qat,
                    act_quant=body_aq,
                    qk_norm=config.qk_norm,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.dec_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(config.dec_dim, eps=config.layer_norm_eps)

        # Optional wider pre-head projection to test sensitive-layer widening
        if config.pred_hidden_dim > 0:
            self.pred_hidden = nn.Sequential(
                Q1Linear(
                    config.dec_dim,
                    config.pred_hidden_dim,
                    bias=True,
                    qat=body_qat,
                    act_quant=body_aq,
                ),
                nn.GELU(approximate="tanh"),
                nn.LayerNorm(config.pred_hidden_dim, eps=config.layer_norm_eps),
            )
            pred_in_dim = config.pred_hidden_dim
        else:
            self.pred_hidden = nn.Identity()
            pred_in_dim = config.dec_dim

        self.decoder_pred = Q1Linear(
            pred_in_dim, config.patch_dim, bias=True, qat=io_qat, act_quant=io_aq
        )

        # Fixed 2D sin-cos positional embeddings
        self.register_buffer(
            "enc_pos_embed",
            build_2d_sincos_pos_embed(config.enc_dim, config.grid_size),
            persistent=False,
        )
        self.register_buffer(
            "dec_pos_embed",
            build_2d_sincos_pos_embed(config.dec_dim, config.grid_size),
            persistent=False,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.mask_token, std=0.02)

        # Residual scaling for deeper Q1_0 stability
        for blocks in (self.enc_blocks, self.dec_blocks):
            scale = 1.0 / math.sqrt(2.0 * max(1, len(blocks)))
            for blk in blocks:
                blk.attn.wo.weight.data.mul_(scale)
                blk.fc2.weight.data.mul_(scale)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W) -> (B, L, P*P*3)``."""
        p = self.config.patch_size
        b, c, h, w = imgs.shape
        gh, gw = h // p, w // p
        x = imgs.reshape(b, c, gh, p, gw, p)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.reshape(b, gh * gw, p * p * c)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """``(B, L, P*P*3) -> (B, 3, H, W)``."""
        p = self.config.patch_size
        c = self.config.in_chans
        g = self.config.grid_size
        b = patches.shape[0]
        x = patches.reshape(b, g, g, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(b, c, g * p, g * p)

    @staticmethod
    def random_masking(
        x: torch.Tensor,
        mask_ratio: float,
        ids_shuffle: Optional[torch.Tensor] = None,
    ):
        """Per-sample random patch masking.

        Returns ``(x_visible, mask, ids_restore)`` where ``mask`` has shape
        ``(B, L)`` with ``0 = keep, 1 = masked``.
        """
        b, n, d = x.shape
        len_keep = max(1, int(round(n * (1.0 - mask_ratio))))

        if ids_shuffle is None:
            noise = torch.rand(b, n, device=x.device)
            ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

        mask = torch.ones(b, n, device=x.device, dtype=x.dtype)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def forward_encoder(
        self,
        imgs: torch.Tensor,
        mask_ratio: float,
        ids_shuffle: Optional[torch.Tensor] = None,
    ):
        patches = self.patchify(imgs)
        x = self.patch_embed(patches) + self.enc_pos_embed.to(patches.dtype)
        x, mask, ids_restore = self.random_masking(x, mask_ratio, ids_shuffle=ids_shuffle)
        for blk in self.enc_blocks:
            x = blk(x)
        x = self.enc_norm(x)
        return x, mask, ids_restore, patches

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(x)
        b, len_keep, d = x.shape
        n = ids_restore.shape[1]
        mask_tokens = self.mask_token.to(x.dtype).expand(b, n - len_keep, d)
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(
            x_full, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, d)
        )
        x_full = x_full + self.dec_pos_embed.to(x_full.dtype)

        for blk in self.dec_blocks:
            x_full = blk(x_full)
        x_full = self.dec_norm(x_full)
        x_full = self.pred_hidden(x_full)
        return self.decoder_pred(x_full)

    def forward(
        self,
        imgs: torch.Tensor,
        mask_ratio: Optional[float] = None,
        ids_shuffle: Optional[torch.Tensor] = None,
        vis_loss_weight: float = 0.0,
    ):
        """Forward pass.

        ``imgs`` should be normalized to ``[-1, 1]``.
        Returns ``(loss, pred_patches, mask, metrics)``.
        """
        mr = self.config.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore, target = self.forward_encoder(
            imgs, mr, ids_shuffle=ids_shuffle
        )
        pred = self.forward_decoder(latent, ids_restore)

        # Per-patch MSE in [-1, 1] space
        per_patch_mse = (pred - target).float().pow(2).mean(dim=-1)  # (B, L)
        mask_f = mask.float()
        masked_mse = (per_patch_mse * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        vis_f = 1.0 - mask_f
        vis_mse = (per_patch_mse * vis_f).sum() / vis_f.sum().clamp(min=1.0)

        loss = masked_mse + vis_loss_weight * vis_mse

        # Since imgs are in [-1, 1], peak-to-peak dynamic range is 2.0 (4.0 squared).
        # Equivalent to MSE in [0, 1] multiplied by 4.
        masked_mse_01 = masked_mse * 0.25
        psnr = 10.0 * torch.log10(1.0 / masked_mse_01.clamp(min=1e-10))
        metrics = {
            "masked_mse": masked_mse.detach(),
            "vis_mse": vis_mse.detach(),
            "psnr": psnr.detach(),
        }
        return loss, pred, mask, metrics

    def param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        q1_params = 0
        fp_linear_params = 0
        for m in self.modules():
            if isinstance(m, Q1Linear):
                if m.qat:
                    q1_params += m.weight.numel()
                else:
                    fp_linear_params += m.weight.numel()
        q1_bytes = int(q1_params * (1.0 + 16.0 / GROUP) / 8.0)
        fp_bytes = int((total - q1_params) * 2)  # assuming BF16/FP16 for non-Q1 params
        return {
            "total_params": total,
            "q1_weight_params": q1_params,
            "fp_linear_params": fp_linear_params,
            "q1_ratio": q1_params / max(1, total),
            "est_model_mb": (q1_bytes + fp_bytes) / (1024 * 1024),
        }
