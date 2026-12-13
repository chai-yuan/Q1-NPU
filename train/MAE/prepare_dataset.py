#!/usr/bin/env python3
"""Download and prepare focused RGB image datasets for Q1-NPU MAE QAT training.

Supported datasets:
  - ``flowers``   : Oxford 102 Flowers (~330 MB, 8,189 crisp flower photos)
  - ``pets-cats`` : Oxford-IIIT Pets cats subset (~790 MB archive -> ~2,400 cat photos)
  - ``pets``      : Oxford-IIIT Pets full set (~7,390 cat + dog photos)
  - ``local``     : Index any existing local directory via ``--local-dir``
  - ``synthetic`` : Generate colorful geometric/gradient RGB images offline for smoke tests
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw
import requests
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
DATA_ROOT = BASE / "data"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

URLS = {
    "flowers": [
        "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
        "https://thor.robots.ox.ac.uk/datasets/flowers-102/102flowers.tgz",
    ],
    "pets": [
        "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
        "https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz",
    ],
}


def download_file(urls: List[str], dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[data] Archive already exists: {dest}")
        return

    last_err = None
    for url in urls:
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            print(f"[data] Downloading {url} (resume={existing} bytes)...")
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416:
                    part.rename(dest)
                    return
                r.raise_for_status()
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                total = int(r.headers.get("content-length", 0)) + (
                    existing if mode == "ab" else 0
                )
                with open(part, mode) as f, tqdm(
                    total=total if total > 0 else None,
                    initial=existing if mode == "ab" else 0,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            part.rename(dest)
            return
        except Exception as e:
            last_err = e
            print(f"[data] Download failed from {url}: {e}")
    raise RuntimeError(f"All download URLs failed: {last_err}")


def is_valid_rgb_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def write_manifest(out_dir: Path, img_paths: List[Path], val_ratio: float, seed: int) -> None:
    rels = sorted(str(p.relative_to(out_dir)) for p in img_paths)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rels))
    n_val = max(16, min(256, int(len(rels) * val_ratio)))
    val = [rels[i] for i in perm[:n_val]]
    train = [rels[i] for i in perm[n_val:]]
    manifest = {
        "total": len(rels),
        "train_count": len(train),
        "val_count": len(val),
        "train": train,
        "val": val,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[data] Wrote {out_dir / 'manifest.json'} (train={len(train)}, val={len(val)})")


def prepare_flowers(out_dir: Path, val_ratio: float, seed: int) -> None:
    archive = DATA_ROOT / "downloads" / "102flowers.tgz"
    download_file(URLS["flowers"], archive)
    img_dir = out_dir / "images"
    if not img_dir.is_dir() or not any(img_dir.iterdir()):
        img_dir.mkdir(parents=True, exist_ok=True)
        print(f"[data] Extracting {archive} -> {img_dir}...")
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and Path(member.name).suffix.lower() in IMG_EXTS:
                    member.name = Path(member.name).name
                    tf.extract(member, path=img_dir)
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    write_manifest(out_dir, imgs, val_ratio, seed)


def prepare_pets(out_dir: Path, cats_only: bool, val_ratio: float, seed: int) -> None:
    archive = DATA_ROOT / "downloads" / "oxford_pets_images.tar.gz"
    download_file(URLS["pets"], archive)
    img_dir = out_dir / "images"
    if not img_dir.is_dir() or not any(img_dir.iterdir()):
        img_dir.mkdir(parents=True, exist_ok=True)
        print(f"[data] Extracting {archive} -> {img_dir} (cats_only={cats_only})...")
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name.startswith(".") or Path(name).suffix.lower() != ".jpg":
                    continue
                # Oxford-IIIT Pets convention: uppercase first letter = Cat breed, lowercase = Dog breed
                if cats_only and not name[0].isupper():
                    continue
                member.name = name
                tf.extract(member, path=img_dir)
    imgs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXTS and is_valid_rgb_image(p):
            imgs.append(p)
        elif p.suffix.lower() in IMG_EXTS:
            p.unlink(missing_ok=True)
    write_manifest(out_dir, imgs, val_ratio, seed)


def prepare_synthetic(out_dir: Path, count: int, size: int, val_ratio: float, seed: int) -> None:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    imgs = []
    for i in range(count):
        # Smooth color gradient background + structured geometric shapes
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
        c1 = rng.uniform(20, 235, size=(3,))
        c2 = rng.uniform(20, 235, size=(3,))
        angle = rng.uniform(0, np.pi)
        t = np.clip(xx * np.cos(angle) + yy * np.sin(angle), 0.0, 1.0)[..., None]
        bg = (c1 * (1.0 - t) + c2 * t).astype(np.uint8)
        im = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(3, 7))):
            col = tuple(int(v) for v in rng.integers(10, 245, size=3))
            cx, cy = int(rng.integers(size // 8, size * 7 // 8)), int(rng.integers(size // 8, size * 7 // 8))
            rx, ry = int(rng.integers(size // 10, size // 3)), int(rng.integers(size // 10, size // 3))
            box = [cx - rx, cy - ry, cx + rx, cy + ry]
            if rng.random() < 0.5:
                draw.ellipse(box, fill=col)
            else:
                draw.rectangle(box, fill=col)
        p = img_dir / f"syn_{i:05d}.png"
        im.save(p)
        imgs.append(p)
    write_manifest(out_dir, imgs, val_ratio, seed)


def prepare_local(local_dir: Path, out_dir: Path, val_ratio: float, seed: int) -> None:
    imgs = sorted(
        p for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not imgs:
        raise FileNotFoundError(f"No images found in {local_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write manifest directly in local_dir if out_dir == local_dir, else copy symlinks
    if out_dir.resolve() == local_dir.resolve():
        write_manifest(out_dir, imgs, val_ratio, seed)
    else:
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        linked = []
        for idx, src in enumerate(imgs):
            dst = img_dir / f"{idx:06d}{src.suffix.lower()}"
            if not dst.exists():
                dst.symlink_to(src.resolve())
            linked.append(dst)
        write_manifest(out_dir, linked, val_ratio, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=["flowers", "pets-cats", "pets", "local", "synthetic"],
        default="flowers",
    )
    p.add_argument("--local-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-count", type=int, default=256)
    p.add_argument("--synthetic-size", type=int, default=128)
    args = p.parse_args()

    out_dir = args.out_dir or (DATA_ROOT / args.dataset)
    if args.dataset == "flowers":
        prepare_flowers(out_dir, args.val_ratio, args.seed)
    elif args.dataset == "pets-cats":
        prepare_pets(out_dir, cats_only=True, val_ratio=args.val_ratio, seed=args.seed)
    elif args.dataset == "pets":
        prepare_pets(out_dir, cats_only=False, val_ratio=args.val_ratio, seed=args.seed)
    elif args.dataset == "synthetic":
        prepare_synthetic(out_dir, args.synthetic_count, args.synthetic_size, args.val_ratio, args.seed)
    elif args.dataset == "local":
        if args.local_dir is None:
            raise ValueError("--local-dir is required for --dataset local")
        prepare_local(args.local_dir, out_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
