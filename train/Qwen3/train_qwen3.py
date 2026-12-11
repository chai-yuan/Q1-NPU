#!/usr/bin/env python3
"""Resumable Q1_0 QAT trainer (Pretrain + Chat SFT) for small Chinese Qwen3 models.

Key features:
  - Q1_0 Quantization-Aware Training (STE) enabled by default so exported GGUFs
    match training behavior without post-training quantization collapse.
  - Two-stage workflow: ``--mode pretrain`` followed by ``--mode sft`` (using
    the exact chat template from ``sw/qwen3/q1-qwen3.c`` and assistant-only loss mask).
  - Bulletproof checkpoint resume (``--resume auto`` by default): atomic writes,
    periodic time-based saves (``--save-minutes``), and graceful Ctrl-C / SIGTERM
    saving so multi-day intermittent CPU training never loses progress.
"""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from prepare_minimind_data import format_chat_prompt
from qwen3_gguf import (
    DEFAULT_CHAT_SAMPLING,
    QWEN3_CHAT_TEMPLATE,
    Qwen3Config,
    export_trained,
    load_tokenizer_json,
)
from qwen3_torch import Qwen3Model

BASE = Path(__file__).resolve().parent
PRESETS = {
    # hidden, layers, ffn, heads, kv_heads  (all 128-aligned for Q1_0 GGUF)
    "micro": (256, 4, 768, 2, 2),      # ~5.0M  (vocab 6.4k)
    "nano": (256, 6, 768, 2, 2),       # ~6.8M  (vocab 6.4k)
    "tiny": (512, 8, 1536, 4, 2),      # ~34M   (vocab 16k)
    "small": (512, 12, 1536, 4, 2),    # ~47M   (vocab 16k)
    "medium": (768, 12, 2048, 6, 2),   # ~88M   (vocab 16k)
    "base": (768, 16, 2304, 6, 2),     # ~123M  (vocab 16k)
    "large": (1024, 20, 2816, 8, 2),   # ~242M  (vocab 16k)
    "xl": (1024, 28, 3072, 8, 4),      # ~369M  (vocab 16k)
}
PRESET_DEFAULT_LR = {
    "micro": (1.5e-3, 1.5e-4),
    "nano": (1.5e-3, 1.5e-4),
    "tiny": (1.0e-3, 1.0e-4),
    "small": (1.0e-3, 1.0e-4),
    "medium": (6.0e-4, 6.0e-5),
    "base": (6.0e-4, 6.0e-5),
    "large": (4.0e-4, 4.0e-5),
    "xl": (4.0e-4, 4.0e-5),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--preset", choices=list(PRESETS), default="medium")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data-minimind")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["auto", "fp32", "fp16", "bf16"],
        default="auto",
        help="Compute precision on CUDA ('auto' selects bf16 on sm>=80, fp16 on sm>=70, fp32 on older GPUs)",
    )
    parser.add_argument("--qat", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable activation gradient checkpointing to cut VRAM usage on larger models / FP32 GPUs",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile() on the model (best on newer CUDA GPUs)",
    )

    # Sequence / batch / schedule
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--lr-period", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)

    # Logging / eval / checkpointing
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument(
        "--save-minutes",
        type=float,
        default=15.0,
        help="Also auto-save latest.pt whenever this many wall-clock minutes elapse",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--threads", type=int, default=8)

    # Resume / initialization / export
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto' resumes out-dir/latest.pt if present; 'none' starts fresh; or pass a .pt path",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Initialize model weights from a prior checkpoint (e.g. pretrain final.pt for SFT)",
    )
    parser.add_argument("--eos-token", default=None)
    parser.add_argument("--export", type=Path, default=None)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true")

    # Sampling during eval
    parser.add_argument("--sample-prompt", default=None)
    parser.add_argument("--sample-tokens", type=int, default=80)
    parser.add_argument("--sample-temp", type=float, default=0.7)
    parser.add_argument("--sample-top-k", type=int, default=40)
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    if choice == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_tokenizer_path(args) -> Path:
    if args.tokenizer is not None:
        return args.tokenizer
    for name in ("tokenizer.json", "tokenizer-zh-8192.json"):
        candidate = args.data_dir / name
        if candidate.is_file():
            return candidate
    return args.data_dir / "tokenizer.json"


def build_config(args, vocab_size: int) -> Qwen3Config:
    hidden, layers, ffn, heads, kv_heads = PRESETS[args.preset]
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=ffn,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=128,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )


def learning_rate(step: int, lr: float, min_lr: float, warmup: int, period: int) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, period - warmup)
    progress = min(1.0, progress)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: Qwen3Model, lr: float, weight_decay: float):
    decay = []
    no_decay = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dim() >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def get_pretrain_batch(data: np.ndarray, batch_size: int, seq_len: int, generator: torch.Generator):
    starts = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack(
        [torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in starts.tolist()]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in starts.tolist()]
    )
    return x, y


class SFTDataset:
    """Memory-mapped SFT conversations with exact assistant-only loss masks."""

    def __init__(self, data_dir: Path, split: str, pad_id: int):
        self.tokens = np.memmap(data_dir / f"sft_{split}_tokens.bin", dtype="<u2", mode="r")
        self.masks = np.memmap(data_dir / f"sft_{split}_mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.memmap(data_dir / f"sft_{split}_offsets.bin", dtype="<u4", mode="r")
        self.count = len(self.offsets) - 1
        self.pad_id = pad_id
        if self.count <= 0:
            raise SystemExit(f"empty SFT split: {split} in {data_dir}")

    def sample_batch(self, batch_size: int, seq_len: int, indices: list[int]):
        x = torch.full((batch_size, seq_len), self.pad_id, dtype=torch.long)
        y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        for row, idx in enumerate(indices):
            start = int(self.offsets[idx])
            end = int(self.offsets[idx + 1])
            tok = self.tokens[start:end].astype(np.int64)
            msk = self.masks[start:end]
            n = min(len(tok) - 1, seq_len)
            if n <= 0:
                continue
            x[row, :n] = torch.from_numpy(tok[:n])
            targets = tok[1 : n + 1].copy()
            targets[msk[1 : n + 1] == 0] = -100
            y[row, :n] = torch.from_numpy(targets)
        return x, y


class SFTBatchCursor:
    """Deterministic epoch-shuffling cursor that serializes cleanly into checkpoints."""

    def __init__(self, count: int, seed: int):
        self.count = count
        self.seed = seed
        self.epoch = 0
        self.pos = 0
        self._order = self._make_order(0)

    def _make_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch * 1000003)
        return rng.permutation(self.count)

    def next_indices(self, n: int) -> list[int]:
        out = []
        while len(out) < n:
            if self.pos >= self.count:
                self.epoch += 1
                self.pos = 0
                self._order = self._make_order(self.epoch)
            take = min(n - len(out), self.count - self.pos)
            out.extend(self._order[self.pos : self.pos + take].tolist())
            self.pos += take
        return out

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos, "seed": self.seed}

    def load_state_dict(self, state: dict) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.pos = int(state["pos"])
        self._order = self._make_order(self.epoch)


def resolve_dtype(choice: str, device: torch.device) -> str:
    if device.type != "cuda":
        return "fp32"
    if choice == "auto":
        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return "bf16"
        if major >= 7:
            return "fp16"
        return "fp32"
    if choice == "bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "--dtype bf16 requested, but this GPU does not support bfloat16; "
            "use --dtype fp32 or --dtype auto"
        )
    return choice


def autocast_ctx(device: torch.device, dtype_name: str):
    if device.type == "cuda":
        if dtype_name == "bf16":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dtype_name == "fp16":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


@torch.no_grad()
def estimate_loss(model, mode, data, args, device, dtype_name: str):
    model.eval()
    losses = []
    if mode == "pretrain":
        gen = torch.Generator().manual_seed(1234)
        for _ in range(args.eval_iters):
            x, y = get_pretrain_batch(data, args.batch, args.seq, gen)
            x, y = to_device(x, device), to_device(y, device)
            with autocast_ctx(device, dtype_name):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, model.config.vocab_size), y.view(-1))
            losses.append(loss.item())
    else:
        cursor = SFTBatchCursor(data.count, seed=1234)
        for _ in range(args.eval_iters):
            x, y = data.sample_batch(args.batch, args.seq, cursor.next_indices(args.batch))
            x, y = to_device(x, device), to_device(y, device)
            with autocast_ctx(device, dtype_name):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, model.config.vocab_size),
                    y.view(-1),
                    ignore_index=-100,
                )
            if torch.isfinite(loss):
                losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def atomic_save_checkpoint(
    path: Path,
    model: Qwen3Model,
    optimizer,
    scaler,
    step: int,
    elapsed_sec: float,
    tokens_seen: int,
    best_val_loss: float,
    args,
    config: Qwen3Config,
    lr_period: int,
    generator: torch.Generator,
    sft_cursor: SFTBatchCursor | None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "step": step,
        "elapsed_sec": elapsed_sec,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "config": dataclasses.asdict(config),
        "preset": args.preset,
        "mode": args.mode,
        "qat": args.qat,
        "data_dir": str(args.data_dir),
        "tokenizer": str(args.tokenizer),
        "lr_period": lr_period,
        "rng_state": generator.get_state(),
        "sft_cursor": sft_cursor.state_dict() if sft_cursor is not None else None,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def export_model(
    model,
    config,
    tokenizer_path,
    out_path,
    name,
    eos_token,
    chat_template=None,
    sampling=None,
):
    tokenizer = load_tokenizer_json(tokenizer_path, eos_token=eos_token)
    if len(tokenizer.tokens) != config.vocab_size:
        raise ValueError("tokenizer and model vocabulary sizes differ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    export_trained(
        config,
        tmp,
        model.export_state(),
        tokenizer,
        name=name,
        chat_template=chat_template,
        sampling=sampling,
    )
    os.replace(tmp, out_path)
    print(
        f"exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, eos={eos_token}:{tokenizer.eos_id})",
        flush=True,
    )


def format_duration(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = BASE / "out" / f"{args.preset}-{args.mode}"
    if args.lr is None:
        pretrain_lr, sft_lr = PRESET_DEFAULT_LR[args.preset]
        args.lr = pretrain_lr if args.mode == "pretrain" else sft_lr
    if args.min_lr is None:
        args.min_lr = args.lr * 0.1
    if args.eos_token is None:
        args.eos_token = "<|im_end|>" if args.mode == "sft" else "<|endoftext|>"
    if args.sample_prompt is None:
        args.sample_prompt = "你好，请介绍一下你自己。" if args.mode == "sft" else "从前，有一个"

    device = resolve_device(args.device)
    dtype_name = resolve_dtype(args.dtype, device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.tokenizer = resolve_tokenizer_path(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.tokenizer.is_file():
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        vocab_size = tokenizer.get_vocab_size()
        eos_id = tokenizer.token_to_id("<|endoftext|>")
        im_end_id = tokenizer.token_to_id("<|im_end|>")
    else:
        if not args.benchmark:
            raise SystemExit(
                f"tokenizer not found: {args.tokenizer}\n"
                f"Run prepare_minimind_data.py first or pass --data-dir / --tokenizer."
            )
        tokenizer = None
        vocab_size = 16384
        eos_id = 0
        im_end_id = 2

    config = build_config(args, vocab_size)
    raw_model = Qwen3Model(config, qat=args.qat, grad_checkpoint=args.grad_checkpoint).to(device)
    model = torch.compile(raw_model) if args.compile else raw_model
    optimizer = make_optimizer(raw_model, args.lr, args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype_name == "fp16"))

    eff_tokens_per_step = args.batch * args.grad_accum * args.seq
    gpu_info = ""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_info = (
            f" gpu={props.name!r} sm={props.major}.{props.minor} "
            f"vram={props.total_memory / (1024 ** 3):.1f}GB"
        )
    print(
        f"mode={args.mode} preset={args.preset} qat={args.qat} device={device} dtype={dtype_name}"
        f"{gpu_info} grad_ckpt={args.grad_checkpoint}\n"
        f"params={raw_model.parameter_count() / 1e6:.2f}M vocab={vocab_size} "
        f"layers={config.num_hidden_layers} hidden={config.hidden_size} ffn={config.intermediate_size} "
        f"seq={args.seq} batch={args.batch}x{args.grad_accum} ({eff_tokens_per_step} tok/step) lr={args.lr:.2e}",
        flush=True,
    )

    if args.benchmark:
        model.train()
        gen = torch.Generator().manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            x = to_device(torch.randint(0, vocab_size, (args.batch, args.seq), generator=gen), device)
            y = to_device(torch.randint(0, vocab_size, (args.batch, args.seq), generator=gen), device)
            with autocast_ctx(device, dtype_name):
                loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        n_iters = 5
        tokens = 0
        for _ in range(n_iters):
            x = to_device(torch.randint(0, vocab_size, (args.batch, args.seq), generator=gen), device)
            y = to_device(torch.randint(0, vocab_size, (args.batch, args.seq), generator=gen), device)
            with autocast_ctx(device, dtype_name):
                loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            tokens += x.numel()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        tps = tokens / elapsed
        mem_str = ""
        if device.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            mem_str = f", peak_vram={peak_gb:.2f}GB"
        print(
            f"benchmark: {tps:.1f} tokens/s, {elapsed / n_iters:.3f} s/microbatch{mem_str}, "
            f"24h ≈ {tps * 86400 / 1e6:.1f}M tokens, 72h ≈ {tps * 86400 * 3 / 1e6:.1f}M tokens",
            flush=True,
        )
        return

    # Resolve resume checkpoint
    resume_path: Path | None = None
    if args.resume == "auto":
        candidate = args.out_dir / "latest.pt"
        if candidate.is_file():
            resume_path = candidate
    elif args.resume != "none":
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")

    start_step = 0
    prior_elapsed = 0.0
    tokens_seen = 0
    best_val_loss = float("inf")
    lr_period = args.lr_period or args.steps
    generator = torch.Generator().manual_seed(args.seed)
    saved_sft_cursor = None

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("config") != dataclasses.asdict(config):
            raise SystemExit(
                f"checkpoint config in {resume_path} does not match preset={args.preset} vocab={vocab_size}"
            )
        if ckpt.get("mode", args.mode) != args.mode:
            raise SystemExit(
                f"checkpoint mode is {ckpt.get('mode')}, but --mode is {args.mode}. "
                f"Use --init-from {resume_path} with a new --out-dir to switch stages."
            )
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler.is_enabled() and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"]) + 1
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        tokens_seen = int(ckpt.get("tokens_seen", start_step * eff_tokens_per_step))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if not args.lr_period:
            lr_period = int(ckpt.get("lr_period", lr_period))
        if ckpt.get("rng_state") is not None:
            generator.set_state(ckpt["rng_state"].cpu())
        saved_sft_cursor = ckpt.get("sft_cursor")
        print(
            f"resumed {resume_path} at step {start_step}/{args.steps} "
            f"(prior {format_duration(prior_elapsed)}, seen {tokens_seen / 1e6:.2f}M tok)",
            flush=True,
        )
    elif args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        if ckpt.get("config") != dataclasses.asdict(config):
            raise SystemExit(f"--init-from config in {args.init_from} does not match current model")
        raw_model.load_state_dict(ckpt["model"])
        print(f"initialized model weights from {args.init_from} (fresh {args.mode} run)", flush=True)

    def run_export():
        if args.no_export:
            return
        default_name = f"qwen3-zh-{args.preset}-{args.mode}.gguf"
        out_path = args.export or (args.out_dir / default_name)
        is_chat = args.mode == "sft"
        export_model(
            raw_model,
            config,
            args.tokenizer,
            out_path,
            name=f"qwen3-zh-{args.preset}-{args.mode}",
            eos_token=args.eos_token,
            chat_template=QWEN3_CHAT_TEMPLATE if is_chat else None,
            sampling=DEFAULT_CHAT_SAMPLING if is_chat else None,
        )

    if args.export_only:
        if resume_path is None and args.init_from is None:
            raise SystemExit("--export-only requires --resume or --init-from")
        run_export()
        return

    # Load dataset
    sft_cursor = None
    if args.mode == "pretrain":
        train_path = args.data_dir / "pretrain_train.bin"
        val_path = args.data_dir / "pretrain_val.bin"
        if not train_path.is_file():
            train_path = args.data_dir / "train.bin"
            val_path = args.data_dir / "val.bin"
        train_data = np.memmap(train_path, dtype="<u2", mode="r")
        val_data = np.memmap(val_path, dtype="<u2", mode="r")
        if len(train_data) <= args.seq + 2 or len(val_data) <= args.seq + 2:
            raise SystemExit("pretrain data is too short for --seq")
        print(
            f"pretrain data: train={len(train_data) / 1e6:.2f}M tok, val={len(val_data) / 1e6:.2f}M tok",
            flush=True,
        )
    else:
        pad_id = eos_id if eos_id is not None else 0
        train_data = SFTDataset(args.data_dir, "train", pad_id=pad_id)
        val_data = SFTDataset(args.data_dir, "val", pad_id=pad_id)
        sft_cursor = SFTBatchCursor(train_data.count, seed=args.seed)
        if saved_sft_cursor is not None:
            sft_cursor.load_state_dict(saved_sft_cursor)
        print(
            f"sft data: train={train_data.count} convs, val={val_data.count} convs "
            f"(epoch={sft_cursor.epoch}, pos={sft_cursor.pos})",
            flush=True,
        )

    if start_step >= args.steps:
        print(f"already reached target steps ({start_step} >= {args.steps})", flush=True)
        run_export()
        return

    # Graceful Ctrl-C / SIGTERM handler so intermittent training never loses progress
    stop_requested = False

    def handle_signal(signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\nreceived signal {signum}, finishing current step and saving latest.pt...",
                flush=True,
            )

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    def run_sample():
        if args.mode == "sft":
            prompt_text = format_chat_prompt(args.sample_prompt)
            stop_ids = [i for i in (im_end_id, eos_id) if i is not None]
        else:
            prompt_text = args.sample_prompt
            stop_ids = [i for i in (eos_id, im_end_id) if i is not None]
        prompt_ids = tokenizer.encode(prompt_text).ids
        toks = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with autocast_ctx(device, dtype_name):
            out = raw_model.generate(
                toks,
                args.sample_tokens,
                eos_ids=stop_ids,
                temperature=args.sample_temp,
                top_k=args.sample_top_k,
            )
        new_ids = out[0, len(prompt_ids) :].tolist()
        reply = tokenizer.decode(new_ids, skip_special_tokens=True)
        print(f"sample [{args.sample_prompt!r}] -> {reply!r}", flush=True)

    model.train()
    session_start = time.time()
    last_log_time = session_start
    last_save_time = session_start
    last_log_step = start_step - 1
    last_completed_step = start_step - 1

    for step in range(start_step, args.steps):
        lr = learning_rate(step, args.lr, args.min_lr, args.warmup, lr_period)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if args.mode == "pretrain":
                x, y = get_pretrain_batch(train_data, args.batch, args.seq, generator)
            else:
                idx = sft_cursor.next_indices(args.batch)
                x, y = train_data.sample_batch(args.batch, args.seq, idx)
            x, y = to_device(x, device), to_device(y, device)
            with autocast_ctx(device, dtype_name):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, vocab_size),
                    y.view(-1),
                    ignore_index=-100,
                )
            if torch.isfinite(loss):
                scaler.scale(loss / args.grad_accum).backward()
                step_loss += loss.item() / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip)
        scaler.step(optimizer)
        scaler.update()

        last_completed_step = step
        tokens_seen += eff_tokens_per_step
        now = time.time()
        total_elapsed = prior_elapsed + (now - session_start)

        if step % args.log_every == 0 or step == start_step:
            steps_done = max(1, step - last_log_step)
            rate = (eff_tokens_per_step * steps_done) / max(now - last_log_time, 1e-9)
            extra = f" epoch {sft_cursor.epoch}" if sft_cursor is not None else ""
            if device.type == "cuda":
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                extra += f" vram {vram_gb:.2f}GB"
            print(
                f"step {step}/{args.steps} loss {step_loss:.4f} lr {lr:.2e} "
                f"tok/s {rate:.0f} seen {tokens_seen / 1e6:.2f}M total {format_duration(total_elapsed)}{extra}",
                flush=True,
            )
            last_log_time = now
            last_log_step = step

        if step > start_step and step % args.eval_every == 0:
            tr_loss = estimate_loss(raw_model, args.mode, train_data, args, device, dtype_name)
            va_loss = estimate_loss(raw_model, args.mode, val_data, args, device, dtype_name)
            marker = ""
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                atomic_save_checkpoint(
                    args.out_dir / "best.pt",
                    raw_model,
                    optimizer,
                    scaler,
                    step,
                    total_elapsed,
                    tokens_seen,
                    best_val_loss,
                    args,
                    config,
                    lr_period,
                    generator,
                    sft_cursor,
                )
                marker = " [best]"
            print(f"eval step {step}: train {tr_loss:.4f} val {va_loss:.4f}{marker}", flush=True)
            run_sample()
            model.train()

        need_step_save = step > start_step and step % args.save_every == 0
        need_time_save = args.save_minutes > 0 and (now - last_save_time) >= args.save_minutes * 60.0
        if need_step_save or need_time_save or stop_requested:
            atomic_save_checkpoint(
                args.out_dir / "latest.pt",
                raw_model,
                optimizer,
                scaler,
                step,
                total_elapsed,
                tokens_seen,
                best_val_loss,
                args,
                config,
                lr_period,
                generator,
                sft_cursor,
            )
            last_save_time = now
            print(f"saved {args.out_dir / 'latest.pt'} (step {step})", flush=True)
            if stop_requested:
                print(
                    "stopped cleanly. Re-run the exact same command later to resume.",
                    flush=True,
                )
                return

    total_elapsed = prior_elapsed + (time.time() - session_start)
    atomic_save_checkpoint(
        args.out_dir / "final.pt",
        raw_model,
        optimizer,
        scaler,
        last_completed_step,
        total_elapsed,
        tokens_seen,
        best_val_loss,
        args,
        config,
        lr_period,
        generator,
        sft_cursor,
    )
    atomic_save_checkpoint(
        args.out_dir / "latest.pt",
        raw_model,
        optimizer,
        scaler,
        last_completed_step,
        total_elapsed,
        tokens_seen,
        best_val_loss,
        args,
        config,
        lr_period,
        generator,
        sft_cursor,
    )
    (args.out_dir / "config.json").write_text(
        json.dumps(
            {
                "config": dataclasses.asdict(config),
                "args": {
                    k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                },
                "dtype": dtype_name,
                "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                "total_elapsed_sec": total_elapsed,
                "tokens_seen": tokens_seen,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"finished! saved {args.out_dir / 'final.pt'}", flush=True)
    run_export()


if __name__ == "__main__":
    main()
