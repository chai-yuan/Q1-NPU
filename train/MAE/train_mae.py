#!/usr/bin/env python3
"""Resumable Q1_0 QAT trainer for Pure-ViT Masked Autoencoder (MAE).

Designed for rapid CPU prototyping (`micro` / `nano`) and GPU scaling
(`tiny` / `small` / `base`), with built-in A/B/C quantization switches
(`fp32`, `q1_body`, `q1_pure`), optional `Q8_G128` activation fake-quant
(`--act-quant`), sensitive-layer dimension overrides (`--dec-dim`,
`--pred-hidden`, `--enc-ffn-dim`, `--dec-ffn-dim`), and automatic visual
reconstruction grids (`Original | Masked | Pure-Pred | Composited`).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import signal
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from mae_torch import MAEConfig, Q1MAE

BASE = Path(__file__).resolve().parent

# (img_size, patch_size, enc_dim, enc_layers, enc_heads, enc_ffn,
#  dec_dim, dec_layers, dec_heads, dec_ffn, default_lr)
PRESETS = {
    "micro": (128, 16, 256, 4, 4, 1024, 256, 2, 4, 1024, 1.5e-3),
    "nano":  (128, 16, 256, 6, 4, 1024, 256, 4, 4, 1024, 1.2e-3),
    "tiny":  (128, 16, 384, 8, 6, 1536, 256, 4, 4, 1024, 8.0e-4),
    "small": (224, 16, 384, 12, 6, 1536, 384, 4, 6, 1536, 6.0e-4),
    "base":  (224, 16, 768, 12, 12, 3072, 512, 8, 8, 2048, 3.0e-4),
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def discover_images(data_dir: Path, split: str) -> List[Path]:
    """Load image paths from ``manifest.json`` if present, else scan directory."""
    manifest = data_dir / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        rels = meta.get(split, [])
        paths = [data_dir / r for r in rels]
        if paths:
            return paths

    # Fallback: recursive scan + deterministic 95/5 split
    all_imgs = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not all_imgs:
        raise FileNotFoundError(
            f"No images found under {data_dir}. Run prepare_dataset.py first."
        )
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(all_imgs))
    n_val = max(8, min(200, int(len(all_imgs) * 0.05)))
    if split == "val":
        return [all_imgs[i] for i in idx[:n_val]]
    return [all_imgs[i] for i in idx[n_val:]]


def load_resized_rgb(path: Path, size: int) -> np.ndarray:
    """Center-crop to square and resize to ``(size, size, 3)`` uint8."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
        if side != size:
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


class ImageMAEDataset(Dataset):
    """Fast RGB image dataset with optional RAM uint8 cache for CPU speed."""

    def __init__(
        self,
        paths: List[Path],
        img_size: int,
        is_train: bool,
        cache_ram: bool = True,
        max_cache_mb: int = 512,
    ):
        self.paths = paths
        self.img_size = img_size
        self.is_train = is_train
        self.cache: Optional[np.ndarray] = None

        est_mb = len(paths) * img_size * img_size * 3 / (1024 * 1024)
        if cache_ram and est_mb <= max_cache_mb:
            buf = np.empty((len(paths), img_size, img_size, 3), dtype=np.uint8)
            for i, p in enumerate(paths):
                buf[i] = load_resized_rgb(p, img_size)
            self.cache = buf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.cache is not None:
            arr = self.cache[idx]
        else:
            arr = load_resized_rgb(self.paths[idx], self.img_size)

        if self.is_train and np.random.random() < 0.5:
            arr = arr[:, ::-1, :].copy()

        # uint8 [0, 255] -> float32 [-1, 1], CHW
        t = torch.from_numpy(arr).permute(2, 0, 1).float()
        t = t.mul_(2.0 / 255.0).sub_(1.0)
        return t


def tensor_to_u8(x: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` tensor in ``[-1, 1]`` to ``(H, W, 3)`` uint8."""
    x = x.detach().float().clamp(-1.0, 1.0)
    x = (x + 1.0) * 127.5
    return x.permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()


def save_reconstruction_grid(
    model: Q1MAE,
    val_imgs: torch.Tensor,
    ids_shuffle: torch.Tensor,
    out_path: Path,
) -> dict:
    """Save a visual comparison grid: Original | Masked | Pure-Pred | Composited."""
    model.eval()
    with torch.no_grad():
        loss, pred_patches, mask, metrics = model(
            val_imgs, ids_shuffle=ids_shuffle
        )
        pred_imgs = model.unpatchify(pred_patches)

        # Build masked input image (gray out masked patches)
        p_dim = model.config.patch_dim
        orig_patches = model.patchify(val_imgs)
        mask_exp = mask.unsqueeze(-1).expand(-1, -1, p_dim)
        masked_patches = torch.where(
            mask_exp > 0.5, torch.zeros_like(orig_patches), orig_patches
        )
        masked_imgs = model.unpatchify(masked_patches)

        # Composited: visible patches from GT, masked patches from model pred
        comp_patches = torch.where(mask_exp > 0.5, pred_patches, orig_patches)
        comp_imgs = model.unpatchify(comp_patches)

    b, _, h, w = val_imgs.shape
    pad = 4
    cols = 4
    grid_h = b * h + (b + 1) * pad
    grid_w = cols * w + (cols + 1) * pad
    canvas = np.full((grid_h, grid_w, 3), 32, dtype=np.uint8)

    for r in range(b):
        row_imgs = [
            tensor_to_u8(val_imgs[r]),
            tensor_to_u8(masked_imgs[r]),
            tensor_to_u8(pred_imgs[r]),
            tensor_to_u8(comp_imgs[r]),
        ]
        y0 = pad + r * (h + pad)
        for c, im in enumerate(row_imgs):
            x0 = pad + c * (w + pad)
            canvas[y0 : y0 + h, x0 : x0 + w] = im

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)
    return {k: float(v.item()) for k, v in metrics.items()}


def evaluate(
    model: Q1MAE,
    val_loader: DataLoader,
    device: torch.device,
    autocast_ctx,
) -> dict:
    model.eval()
    total_mse = 0.0
    total_vis_mse = 0.0
    n_batches = 0
    # Deterministic masking per batch during validation
    g = torch.Generator(device=device)
    g.manual_seed(12345)
    with torch.no_grad():
        for imgs in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            b = imgs.shape[0]
            noise = torch.rand(b, model.config.num_patches, generator=g, device=device)
            ids_shuffle = torch.argsort(noise, dim=1)
            with autocast_ctx():
                _, _, _, m = model(imgs, ids_shuffle=ids_shuffle)
            total_mse += float(m["masked_mse"].item())
            total_vis_mse += float(m["vis_mse"].item())
            n_batches += 1
    avg_mse = total_mse / max(1, n_batches)
    avg_vis_mse = total_vis_mse / max(1, n_batches)
    psnr = 10.0 * math.log10(1.0 / max(avg_mse * 0.25, 1e-10))
    return {"val_masked_mse": avg_mse, "val_vis_mse": avg_vis_mse, "val_psnr": psnr}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=list(PRESETS), default="micro")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)

    # Resolution & masking overrides
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--mask-ratio", type=float, default=0.75)

    # Quantization switches
    p.add_argument(
        "--quant-mode",
        choices=["fp32", "q1_body", "q1_pure"],
        default="q1_pure",
        help="fp32: full precision; q1_body: Q1_0 body + FP I/O; q1_pure: 100%% Q1_0",
    )
    p.add_argument(
        "--act-quant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Q8_G128 dynamic activation quantization (matches hw/v3 W1A8)",
    )
    p.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply LayerNorm to Q and K heads for 1-bit stability",
    )

    # Sensitive-layer dimension overrides (all recommended to be multiples of 128)
    p.add_argument("--enc-dim", type=int, default=None)
    p.add_argument("--enc-layers", type=int, default=None)
    p.add_argument("--enc-ffn-dim", type=int, default=None)
    p.add_argument("--dec-dim", type=int, default=None)
    p.add_argument("--dec-layers", type=int, default=None)
    p.add_argument("--dec-ffn-dim", type=int, default=None)
    p.add_argument(
        "--pred-hidden",
        type=int,
        default=0,
        help="Optional wider Q1Linear hidden dim right before decoder_pred (0 = disabled)",
    )

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--vis-loss-weight", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--max-images", type=int, default=0, help="Cap train set size (0 = all)")
    p.add_argument("--cache-ram", action=argparse.BooleanOptionalAction, default=True)

    # Runtime & checkpointing
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default="auto", help="auto | none | path/to/ckpt.pt")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_amp = False
    amp_dtype = torch.float32
    if device.type == "cuda":
        if args.dtype == "auto":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            use_amp = True
        elif args.dtype in ("bf16", "fp16"):
            amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
            use_amp = True

    def autocast_ctx():
        if use_amp:
            return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        return contextlib.nullcontext()

    (
        p_img,
        p_patch,
        p_edim,
        p_elayers,
        p_eheads,
        p_effn,
        p_ddim,
        p_dlayers,
        p_dheads,
        p_dffn,
        p_lr,
    ) = PRESETS[args.preset]

    enc_dim = args.enc_dim or p_edim
    dec_dim = args.dec_dim or p_ddim
    # Keep head_dim = 64 when overriding dims if divisible
    enc_heads = p_eheads if enc_dim == p_edim else max(1, enc_dim // 64)
    dec_heads = p_dheads if dec_dim == p_ddim else max(1, dec_dim // 64)

    cfg = MAEConfig(
        img_size=args.img_size or p_img,
        patch_size=args.patch_size or p_patch,
        enc_dim=enc_dim,
        enc_layers=args.enc_layers or p_elayers,
        enc_heads=enc_heads,
        enc_ffn_dim=args.enc_ffn_dim or (p_effn if enc_dim == p_edim else enc_dim * 4),
        dec_dim=dec_dim,
        dec_layers=args.dec_layers or p_dlayers,
        dec_heads=dec_heads,
        dec_ffn_dim=args.dec_ffn_dim or (p_dffn if dec_dim == p_ddim else dec_dim * 4),
        pred_hidden_dim=args.pred_hidden,
        mask_ratio=args.mask_ratio,
        quant_mode=args.quant_mode,
        act_quant=args.act_quant,
        qk_norm=args.qk_norm,
    )
    cfg.validate()

    lr = args.lr if args.lr is not None else p_lr
    if args.out_dir is None:
        tag = f"{args.preset}-{cfg.img_size}-{cfg.quant_mode}"
        if cfg.act_quant:
            tag += "-w1a8"
        if cfg.pred_hidden_dim > 0:
            tag += f"-ph{cfg.pred_hidden_dim}"
        out_dir = BASE / "out" / tag
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8"
    )

    train_paths = discover_images(args.data_dir, "train")
    val_paths = discover_images(args.data_dir, "val")
    if args.max_images > 0:
        train_paths = train_paths[: args.max_images]

    print(f"[MAE] Loading dataset from {args.data_dir} (train={len(train_paths)}, val={len(val_paths)})...")
    t0 = time.time()
    train_ds = ImageMAEDataset(train_paths, cfg.img_size, is_train=True, cache_ram=args.cache_ram)
    val_ds = ImageMAEDataset(val_paths, cfg.img_size, is_train=False, cache_ram=args.cache_ram)
    print(
        f"[MAE] Dataset ready in {time.time() - t0:.1f}s "
        f"(ram_cached={train_ds.cache is not None}, img={cfg.img_size}x{cfg.img_size}, "
        f"patch={cfg.patch_size} -> {cfg.num_patches} tokens, patch_dim={cfg.patch_dim})"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=0,
    )

    # Fixed validation samples & mask for visual tracking across epochs
    n_vis = min(6, len(val_ds))
    vis_imgs = torch.stack([val_ds[i] for i in range(n_vis)], dim=0).to(device)
    vis_gen = torch.Generator(device=device).manual_seed(2026)
    vis_ids_shuffle = torch.argsort(
        torch.rand(n_vis, cfg.num_patches, generator=vis_gen, device=device), dim=1
    )

    model = Q1MAE(cfg).to(device)
    ps = model.param_summary()
    print(
        f"[MAE] preset={args.preset} quant={cfg.quant_mode} act_quant={cfg.act_quant} "
        f"enc=({cfg.enc_dim}x{cfg.enc_layers}, ffn={cfg.enc_ffn_dim}) "
        f"dec=({cfg.dec_dim}x{cfg.dec_layers}, ffn={cfg.dec_ffn_dim}, pred_hidden={cfg.pred_hidden_dim})"
    )
    print(
        f"[MAE] params={ps['total_params']/1e6:.2f}M "
        f"(Q1_0={ps['q1_weight_params']/1e6:.2f}M [{ps['q1_ratio']*100:.1f}%], "
        f"est_size={ps['est_model_mb']:.2f} MB) device={device}"
    )

    # Weight decay only on 2D weights (not biases / LayerNorm / mask_token)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    ckpt_path = out_dir / "latest.pt"
    start_epoch = 1
    best_psnr = -1e9
    if args.resume != "none":
        load_p = ckpt_path if args.resume == "auto" else Path(args.resume)
        if load_p.is_file():
            state = torch.load(load_p, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state["epoch"]) + 1
            best_psnr = float(state.get("best_psnr", -1e9))
            print(f"[MAE] Resumed from {load_p} (next epoch={start_epoch}, best_psnr={best_psnr:.2f} dB)")

    stop_requested = False

    def handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[MAE] Signal {signum} received; saving checkpoint after current epoch...")

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    def save_ckpt(path: Path, epoch: int):
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": epoch,
                "config": dataclasses.asdict(cfg),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_psnr": best_psnr,
            },
            tmp,
        )
        os.replace(tmp, path)

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = int(args.warmup_epochs * len(train_loader))
    metrics_file = out_dir / "metrics.jsonl"

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))

    global_step = (start_epoch - 1) * len(train_loader)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        ep_loss = 0.0
        ep_psnr = 0.0
        n_steps = 0

        for imgs in train_loader:
            cur_lr = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                loss, _, _, m = model(imgs, vis_loss_weight=args.vis_loss_weight)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            ep_loss += float(m["masked_mse"].item())
            ep_psnr += float(m["psnr"].item())
            n_steps += 1
            global_step += 1

        dt = time.time() - ep_t0
        train_mse = ep_loss / max(1, n_steps)
        train_psnr = ep_psnr / max(1, n_steps)
        imgs_per_sec = (n_steps * args.batch_size) / max(dt, 1e-6)

        rec = {
            "epoch": epoch,
            "lr": get_lr(max(0, global_step - 1)),
            "train_masked_mse": round(train_mse, 6),
            "train_psnr": round(train_psnr, 3),
            "sec": round(dt, 2),
            "imgs_per_sec": round(imgs_per_sec, 1),
        }

        do_eval = (epoch == 1) or (epoch % args.eval_every == 0) or (epoch == args.epochs) or stop_requested
        if do_eval:
            val_m = evaluate(model, val_loader, device, autocast_ctx)
            rec.update({k: round(v, 5) for k, v in val_m.items()})
            sample_path = out_dir / "samples" / f"epoch_{epoch:04d}.png"
            save_reconstruction_grid(model, vis_imgs, vis_ids_shuffle, sample_path)
            if val_m["val_psnr"] > best_psnr:
                best_psnr = val_m["val_psnr"]
                save_ckpt(out_dir / "best.pt", epoch)
            save_ckpt(ckpt_path, epoch)
            print(
                f"epoch {epoch:03d}/{args.epochs:03d} | "
                f"train_mse={train_mse:.4f} psnr={train_psnr:.2f}dB | "
                f"val_mse={val_m['val_masked_mse']:.4f} val_psnr={val_m['val_psnr']:.2f}dB | "
                f"{imgs_per_sec:.1f} img/s ({dt:.1f}s) | saved {sample_path.name}"
            )
        else:
            print(
                f"epoch {epoch:03d}/{args.epochs:03d} | "
                f"train_mse={train_mse:.4f} psnr={train_psnr:.2f}dB | "
                f"{imgs_per_sec:.1f} img/s ({dt:.1f}s)"
            )

        with metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if stop_requested:
            break

    print(f"[MAE] Done. Output directory: {out_dir} (best val_psnr={best_psnr:.2f} dB)")


if __name__ == "__main__":
    main()
