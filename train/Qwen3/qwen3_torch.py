#!/usr/bin/env python3
"""Qwen3-shaped PyTorch model with Q1_0 QAT (STE) for GGUF export."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from qwen3_gguf import GROUP, Qwen3Config


def fake_q1_0(weight: torch.Tensor) -> torch.Tensor:
    """Straight-through fake quantization matching qwen3_gguf.pack_q1_0.

    Each 128-element group along the last dimension is replaced by
    ``+scale`` (w >= 0) or ``-scale`` (w < 0), where ``scale = mean(|w|)``.
    Gradients pass straight through to the latent FP32 master weights.
    """
    w_g = weight.view(weight.shape[0], -1, GROUP)
    scale = w_g.float().abs().mean(dim=-1, keepdim=True).to(weight.dtype)
    q = torch.where(w_g >= 0, scale, -scale).view_as(weight)
    return weight + (q - weight).detach()


class Q1Linear(nn.Linear):
    """Linear layer that optionally applies Q1_0 fake quantization in forward."""

    def __init__(self, in_features: int, out_features: int, qat: bool = True):
        super().__init__(in_features, out_features, bias=False)
        self.qat = qat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_q1_0(self.weight) if self.qat else self.weight
        return F.linear(x, w)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def build_rope(head_dim: int, max_seq: int, base: float):
    half = head_dim // 2
    index = torch.arange(half, dtype=torch.float32)
    inv_freq = base ** (-2.0 * index / head_dim)
    positions = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    first = x[..., :half]
    second = x[..., half:]
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, config: Qwen3Config, qat: bool = True):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.kv_mul = self.heads // self.kv_heads
        self.wq = Q1Linear(config.hidden_size, config.hidden_size, qat=qat)
        self.wk = Q1Linear(config.hidden_size, config.kv_size, qat=qat)
        self.wv = Q1Linear(config.hidden_size, config.kv_size, qat=qat)
        self.wo = Q1Linear(config.hidden_size, config.hidden_size, qat=qat)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.wq(x).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(x).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq, self.kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.kv_mul > 1:
            k = k.repeat_interleave(self.kv_mul, dim=1)
            v = v.repeat_interleave(self.kv_mul, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.wo(y)


class Block(nn.Module):
    def __init__(self, config: Qwen3Config, qat: bool = True):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = Attention(config, qat=qat)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_gate = Q1Linear(config.hidden_size, config.intermediate_size, qat=qat)
        self.ffn_up = Q1Linear(config.hidden_size, config.intermediate_size, qat=qat)
        self.ffn_down = Q1Linear(config.intermediate_size, config.hidden_size, qat=qat)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.ffn_norm(x)
        x = x + self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))
        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config, qat: bool = True, grad_checkpoint: bool = False):
        super().__init__()
        config.validate()
        self.config = config
        self.qat = qat
        self.grad_checkpoint = grad_checkpoint
        self.token_embd = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            [Block(config, qat=qat) for _ in range(config.num_hidden_layers)]
        )
        self.output_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embd.weight

        self.apply(self._init_weights)
        # Scale residual output projections for stable training in deeper models
        resid_std = 0.02 / math.sqrt(2.0 * config.num_hidden_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn_down.weight, mean=0.0, std=resid_std)
        self.lm_head.weight = self.token_embd.weight
        cos, sin = build_rope(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_qat(self, enabled: bool) -> None:
        self.qat = enabled
        for module in self.modules():
            if isinstance(module, Q1Linear):
                module.qat = enabled

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, seq = tokens.shape
        if seq > self.config.max_position_embeddings:
            raise ValueError("sequence exceeds max_position_embeddings")
        emb_w = fake_q1_0(self.token_embd.weight) if self.qat else self.token_embd.weight
        x = F.embedding(tokens, emb_w)
        cos = self.rope_cos[:seq][None, None, :, :].to(dtype=x.dtype)
        sin = self.rope_sin[:seq][None, None, :, :].to(dtype=x.dtype)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
        return F.linear(self.output_norm(x), emb_w)

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int,
        eos_ids=None,
        temperature: float = 0.7,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
    ) -> torch.Tensor:
        self.eval()
        if eos_ids is None:
            stop_set = set()
        elif isinstance(eos_ids, int):
            stop_set = {eos_ids}
        else:
            stop_set = set(eos_ids)

        for _ in range(max_new_tokens):
            context = tokens[:, -self.config.max_position_embeddings :]
            logits = self(context)[:, -1, :].float()

            if repetition_penalty != 1.0 and tokens.shape[1] > 0:
                for b in range(tokens.shape[0]):
                    seen = torch.unique(tokens[b, -64:])
                    scores = logits[b, seen]
                    logits[b, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0 and top_k < logits.shape[-1]:
                    v, _ = torch.topk(logits, top_k, dim=-1)
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)
            if stop_set and all(int(t) in stop_set for t in next_token.view(-1).tolist()):
                break
        return tokens

    def export_state(self):
        state = {
            "token_embd.weight": self.token_embd.weight.detach().float().cpu().numpy(),
            "output_norm.weight": self.output_norm.weight.detach().float().cpu().numpy(),
        }
        for index, block in enumerate(self.blocks):
            prefix = f"blk.{index}."
            state[prefix + "attn_norm.weight"] = (
                block.attn_norm.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_q.weight"] = (
                block.attn.wq.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_k.weight"] = (
                block.attn.wk.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_v.weight"] = (
                block.attn.wv.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_output.weight"] = (
                block.attn.wo.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_q_norm.weight"] = (
                block.attn.q_norm.weight.detach().float().cpu().numpy()
            )
            state[prefix + "attn_k_norm.weight"] = (
                block.attn.k_norm.weight.detach().float().cpu().numpy()
            )
            state[prefix + "ffn_norm.weight"] = (
                block.ffn_norm.weight.detach().float().cpu().numpy()
            )
            state[prefix + "ffn_gate.weight"] = (
                block.ffn_gate.weight.detach().float().cpu().numpy()
            )
            state[prefix + "ffn_up.weight"] = (
                block.ffn_up.weight.detach().float().cpu().numpy()
            )
            state[prefix + "ffn_down.weight"] = (
                block.ffn_down.weight.detach().float().cpu().numpy()
            )
        return state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
