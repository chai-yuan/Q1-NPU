#!/usr/bin/env python3
"""Prepare Chinese pretrain + SFT datasets and a Qwen2-compatible BPE tokenizer.

Downloads (with resume support) MiniMind datasets such as ``pretrain_t2t.jsonl``
and ``sft_t2t.jsonl`` (or ``pretrain_t2t_mini.jsonl`` / ``sft_t2t_mini.jsonl``)
from ``jingyaogong/minimind_dataset`` / ModelScope (or reads one or more local
``.jsonl`` / ``.jsonl.gz`` files) and streams them into:

  - ``tokenizer.json`` (Qwen2 pre-tokenization + ByteLevel BPE, matching sw/util/q1-bpe.c)
  - ``pretrain_train.bin`` / ``pretrain_val.bin`` (uint16 flat token arrays)
  - ``sft_{train,val}_tokens.bin`` (uint16), ``sft_{train,val}_mask.bin`` (uint8),
    ``sft_{train,val}_offsets.bin`` (uint32)

SFT conversations are formatted with the exact chat template expected by
``sw/qwen3/q1-qwen3.c``:

    <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>\n

with loss mask = 1 only on ``{assistant}<|im_end|>``.
"""

import argparse
import gzip
import json
import random
import shutil
import subprocess
import urllib.request
from array import array
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

BASE = Path(__file__).resolve().parent
HF_REPO = "jingyaogong/minimind_dataset"
MS_REPO = "gongjy/minimind_dataset"

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
]

QWEN2_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CHAT_USER_PREFIX = "<|im_start|>user\n"
CHAT_ASST_PREFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CHAT_TURN_SUFFIX = "<|im_end|>\n"

FLUSH_TOKENS = 1_000_000


def format_chat_prompt(user_text: str) -> str:
    """Exact single-turn prompt format used by sw/qwen3/q1-qwen3.c."""
    return f"{CHAT_USER_PREFIX}{user_text}{CHAT_ASST_PREFIX}"


def clean_pretrain_text(text: str) -> str:
    for tok in SPECIAL_TOKENS:
        text = text.replace(tok, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def build_dataset_url(args, filename: str) -> str:
    if args.hf_endpoint:
        endpoint = args.hf_endpoint.rstrip("/")
        return f"{endpoint}/datasets/{HF_REPO}/resolve/main/{filename}"
    if args.mirror or args.source == "mirror":
        return f"https://hf-mirror.com/datasets/{HF_REPO}/resolve/main/{filename}"
    if args.source == "modelscope":
        return f"https://www.modelscope.cn/datasets/{MS_REPO}/resolve/master/{filename}"
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{filename}"


def download_file(url: str, dest: Path, redownload: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not redownload:
        print(f"[download] reusing cached {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    if redownload and part.exists():
        part.unlink()

    curl = shutil.which("curl")
    print(f"[download] fetching {url} -> {dest}", flush=True)
    if curl is not None:
        cmd = [
            curl,
            "-fSL",
            "-C",
            "-",
            "--retry",
            "5",
            "--connect-timeout",
            "30",
            "-A",
            "q1-npu-qwen3-data/3.0",
            "-o",
            str(part),
            url,
        ]
        subprocess.run(cmd, check=True)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "q1-npu-qwen3-data/3.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    part.replace(dest)
    print(f"[download] saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def iter_pretrain_docs(paths: list[Path], limit: int):
    count = 0
    for path in paths:
        with open_jsonl(path) as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                text = clean_pretrain_text(
                    rec.get("text") or rec.get("content") or rec.get("story_zh") or ""
                )
                if len(text) < 20:
                    continue
                yield text
                count += 1
                if limit > 0 and count >= limit:
                    return


def extract_sft_pairs(rec: dict) -> list[tuple[str, str]]:
    turns = rec.get("conversations")
    if isinstance(turns, list) and len(turns) >= 2:
        pairs = []
        i = 0
        while i + 1 < len(turns):
            u = turns[i]
            a = turns[i + 1]
            if isinstance(u, dict) and isinstance(a, dict):
                u_role = u.get("role") or u.get("from")
                a_role = a.get("role") or a.get("from")
                if u_role in ("user", "human") and a_role in ("assistant", "gpt"):
                    uc = (u.get("content") or u.get("value") or "").strip()
                    ac = (a.get("content") or a.get("value") or "").strip()
                    if uc and ac:
                        pairs.append((uc, ac))
                    i += 2
                    continue
            i += 1
        return pairs

    # Alpaca-style fallback: instruction / input / output
    instruction = (rec.get("instruction") or "").strip()
    output = (rec.get("output") or "").strip()
    if instruction and output:
        inp = (rec.get("input") or "").strip()
        user_text = f"{instruction}\n{inp}" if inp else instruction
        return [(user_text, output)]
    return []


def iter_sft_conversations(paths: list[Path], limit: int):
    count = 0
    for path in paths:
        with open_jsonl(path) as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                pairs = extract_sft_pairs(rec)
                if not pairs:
                    continue
                yield pairs
                count += 1
                if limit > 0 and count >= limit:
                    return


def reservoir_add(reservoir: list[str], seen: int, item: str, k: int, rng: random.Random) -> int:
    seen += 1
    if k <= 0 or len(reservoir) < k:
        reservoir.append(item)
    else:
        j = rng.randrange(seen)
        if j < k:
            reservoir[j] = item
    return seen


def build_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(QWEN2_SPLIT), behavior="isolated", invert=False
            ),
            byte_level,
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
    return tokenizer


def stream_encode_pretrain(
    tokenizer: Tokenizer,
    paths: list[Path],
    limit: int,
    val_ratio: float,
    seed: int,
    out_dir: Path,
):
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise RuntimeError("tokenizer is missing <|endoftext|>")

    rng = random.Random(seed)
    train_buf = array("H")
    val_buf = array("H")
    train_tokens = 0
    val_tokens = 0
    docs_seen = 0

    train_path = out_dir / "pretrain_train.bin"
    val_path = out_dir / "pretrain_val.bin"
    with open(train_path, "wb") as f_tr, open(val_path, "wb") as f_va:
        for text in iter_pretrain_docs(paths, limit):
            ids = tokenizer.encode(text).ids
            is_val = rng.random() < val_ratio
            buf = val_buf if is_val else train_buf
            buf.extend(ids)
            buf.append(eos_id)
            docs_seen += 1

            if len(train_buf) >= FLUSH_TOKENS:
                np.asarray(train_buf, dtype="<u2").tofile(f_tr)
                train_tokens += len(train_buf)
                train_buf = array("H")
            if len(val_buf) >= FLUSH_TOKENS:
                np.asarray(val_buf, dtype="<u2").tofile(f_va)
                val_tokens += len(val_buf)
                val_buf = array("H")

            if docs_seen % 100000 == 0:
                print(
                    f"[pretrain] tokenized {docs_seen} docs -> "
                    f"train={(train_tokens + len(train_buf)) / 1e6:.1f}M, "
                    f"val={(val_tokens + len(val_buf)) / 1e6:.2f}M tokens",
                    flush=True,
                )

        if train_buf:
            np.asarray(train_buf, dtype="<u2").tofile(f_tr)
            train_tokens += len(train_buf)
        if val_buf:
            np.asarray(val_buf, dtype="<u2").tofile(f_va)
            val_tokens += len(val_buf)

    if docs_seen < 100:
        raise RuntimeError(f"too few pretrain docs loaded: {docs_seen}")
    print(
        f"[pretrain] saved {docs_seen} docs -> train={train_tokens} tokens, val={val_tokens} tokens",
        flush=True,
    )
    return docs_seen, train_tokens, val_tokens


class _SFTWriter:
    def __init__(self, out_dir: Path, split: str):
        self.f_tok = open(out_dir / f"sft_{split}_tokens.bin", "wb")
        self.f_msk = open(out_dir / f"sft_{split}_mask.bin", "wb")
        self.f_off = open(out_dir / f"sft_{split}_offsets.bin", "wb")
        self.tok_buf = array("H")
        self.msk_buf = array("B")
        self.off_buf = array("I", [0])
        self.total_tokens = 0
        self.kept = 0

    def add_sample(self, seq_tokens: list[int], seq_masks: list[int]):
        if len(seq_tokens) < 8 or sum(seq_masks) <= 0:
            return
        next_total = self.total_tokens + len(seq_tokens)
        if next_total >= (1 << 32):
            raise RuntimeError("SFT token count exceeds uint32 offset limit")
        self.tok_buf.extend(seq_tokens)
        self.msk_buf.extend(seq_masks)
        self.total_tokens = next_total
        self.off_buf.append(self.total_tokens)
        self.kept += 1
        if len(self.tok_buf) >= FLUSH_TOKENS:
            self.flush()

    def flush(self):
        if self.tok_buf:
            np.asarray(self.tok_buf, dtype="<u2").tofile(self.f_tok)
            np.asarray(self.msk_buf, dtype=np.uint8).tofile(self.f_msk)
            self.tok_buf = array("H")
            self.msk_buf = array("B")
        if self.off_buf:
            np.asarray(self.off_buf, dtype="<u4").tofile(self.f_off)
            self.off_buf = array("I")

    def close(self):
        self.flush()
        self.f_tok.close()
        self.f_msk.close()
        self.f_off.close()


def stream_encode_sft(
    tokenizer: Tokenizer,
    paths: list[Path],
    limit: int,
    max_tokens: int,
    val_ratio: float,
    seed: int,
    out_dir: Path,
):
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    if im_end_id is None:
        raise RuntimeError("tokenizer is missing <|im_end|>")
    newline_ids = tokenizer.encode("\n").ids

    rng = random.Random(seed + 1)
    tr = _SFTWriter(out_dir, "train")
    va = _SFTWriter(out_dir, "val")
    convs_seen = 0
    dropped = 0

    try:
        for pairs in iter_sft_conversations(paths, limit):
            writer = va if rng.random() < val_ratio else tr
            seq_tokens = []
            seq_masks = []
            for user_text, asst_text in pairs:
                prompt_ids = tokenizer.encode(format_chat_prompt(user_text)).ids
                asst_ids = tokenizer.encode(asst_text).ids + [im_end_id]
                turn_tokens = prompt_ids + asst_ids + newline_ids
                turn_masks = [0] * len(prompt_ids) + [1] * len(asst_ids) + [0] * len(newline_ids)

                if len(turn_tokens) > max_tokens:
                    dropped += 1
                    continue
                if seq_tokens and len(seq_tokens) + len(turn_tokens) > max_tokens:
                    writer.add_sample(seq_tokens, seq_masks)
                    seq_tokens = []
                    seq_masks = []
                seq_tokens.extend(turn_tokens)
                seq_masks.extend(turn_masks)

            writer.add_sample(seq_tokens, seq_masks)
            convs_seen += 1
            if convs_seen % 100000 == 0:
                print(
                    f"[sft] tokenized {convs_seen} convs -> "
                    f"train={tr.kept} ({tr.total_tokens / 1e6:.1f}M tok), "
                    f"val={va.kept} ({va.total_tokens / 1e6:.2f}M tok), dropped={dropped}",
                    flush=True,
                )
    finally:
        tr.close()
        va.close()

    if convs_seen < 100:
        raise RuntimeError(f"too few SFT conversations loaded: {convs_seen}")
    print(
        f"[sft] saved {convs_seen} convs -> train={tr.kept} ({tr.total_tokens} tokens), "
        f"val={va.kept} ({va.total_tokens} tokens), dropped={dropped}",
        flush=True,
    )
    return tr.kept, tr.total_tokens, va.kept, va.total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=BASE / "data-minimind")
    parser.add_argument(
        "--source",
        choices=["hf", "mirror", "modelscope"],
        default="hf",
        help="Download source: hf (huggingface.co), mirror (hf-mirror.com), or modelscope (modelscope.cn)",
    )
    parser.add_argument("--hf-endpoint", default=None)
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Shortcut for --source mirror (hf-mirror.com)",
    )
    parser.add_argument(
        "--pretrain-dataset",
        default="pretrain_t2t.jsonl",
        help="Dataset filename in minimind_dataset repo (e.g. pretrain_t2t.jsonl, pretrain_t2t_mini.jsonl)",
    )
    parser.add_argument(
        "--sft-dataset",
        default="sft_t2t.jsonl",
        help="Dataset filename in minimind_dataset repo (e.g. sft_t2t.jsonl, sft_t2t_mini.jsonl)",
    )
    parser.add_argument(
        "--pretrain-file",
        type=Path,
        action="append",
        default=None,
        help="Local pretrain .jsonl/.jsonl.gz file (repeatable to merge multiple corpora)",
    )
    parser.add_argument(
        "--sft-file",
        type=Path,
        action="append",
        default=None,
        help="Local SFT .jsonl/.jsonl.gz file (repeatable to merge multiple corpora)",
    )
    parser.add_argument("--redownload", action="store_true", help="Force re-downloading cached raw files")
    parser.add_argument(
        "--pretrain-docs",
        type=int,
        default=0,
        help="Max pretrain docs to process (0 = all docs in source)",
    )
    parser.add_argument(
        "--sft-convs",
        type=int,
        default=0,
        help="Max SFT conversations to process (0 = all conversations in source)",
    )
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--tokenizer", type=Path, default=None, help="Reuse an existing tokenizer.json")
    parser.add_argument("--tokenizer-sample", type=int, default=150000)
    parser.add_argument("--max-sft-tokens", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    if args.vocab_size > 65535:
        raise SystemExit("--vocab-size must be <= 65535 (tokens are stored as uint16)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw"

    pretrain_paths: list[Path] = []
    if not args.skip_pretrain:
        if args.pretrain_file:
            pretrain_paths = list(args.pretrain_file)
        else:
            url = build_dataset_url(args, args.pretrain_dataset)
            pretrain_paths = [download_file(url, raw_dir / args.pretrain_dataset, args.redownload)]

    sft_paths: list[Path] = []
    if not args.skip_sft:
        if args.sft_file:
            sft_paths = list(args.sft_file)
        else:
            url = build_dataset_url(args, args.sft_dataset)
            sft_paths = [download_file(url, raw_dir / args.sft_dataset, args.redownload)]

    tokenizer_path = args.out_dir / "tokenizer.json"
    if args.tokenizer is not None:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer_path.write_text(tokenizer.to_str(), encoding="utf-8")
        print(f"reused tokenizer from {args.tokenizer} (vocab={tokenizer.get_vocab_size()})", flush=True)
    else:
        rng = random.Random(args.seed)
        reservoir: list[str] = []
        seen = 0
        if pretrain_paths:
            print(f"[tokenizer] sampling from {len(pretrain_paths)} pretrain file(s)...", flush=True)
            for text in iter_pretrain_docs(pretrain_paths, args.pretrain_docs):
                seen = reservoir_add(reservoir, seen, text, args.tokenizer_sample, rng)
        if sft_paths:
            print(f"[tokenizer] sampling from {len(sft_paths)} SFT file(s)...", flush=True)
            sft_cap = min(args.sft_convs, 60000) if args.sft_convs > 0 else 60000
            for pairs in iter_sft_conversations(sft_paths, sft_cap):
                for u, a in pairs:
                    seen = reservoir_add(reservoir, seen, u + "\n" + a, args.tokenizer_sample, rng)
        if not reservoir:
            raise RuntimeError("no texts available to train tokenizer")
        print(
            f"[tokenizer] training BPE vocab={args.vocab_size} on {len(reservoir)} sampled texts "
            f"(from {seen} total)",
            flush=True,
        )
        tokenizer = build_tokenizer(reservoir, args.vocab_size)
        tokenizer_path.write_text(tokenizer.to_str(), encoding="utf-8")

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "eos_id": tokenizer.token_to_id("<|endoftext|>"),
        "im_start_id": tokenizer.token_to_id("<|im_start|>"),
        "im_end_id": tokenizer.token_to_id("<|im_end|>"),
    }

    if pretrain_paths:
        docs_seen, tr_tok, va_tok = stream_encode_pretrain(
            tokenizer, pretrain_paths, args.pretrain_docs, args.val_ratio, args.seed, args.out_dir
        )
        meta["pretrain_docs"] = int(docs_seen)
        meta["pretrain_train_tokens"] = int(tr_tok)
        meta["pretrain_val_tokens"] = int(va_tok)

    if sft_paths:
        tr_kept, tr_tok, va_kept, va_tok = stream_encode_sft(
            tokenizer,
            sft_paths,
            args.sft_convs,
            args.max_sft_tokens,
            args.val_ratio,
            args.seed,
            args.out_dir,
        )
        meta["sft_train_convs"] = int(tr_kept)
        meta["sft_train_tokens"] = int(tr_tok)
        meta["sft_val_convs"] = int(va_kept)
        meta["sft_val_tokens"] = int(va_tok)

    (args.out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sample = format_chat_prompt("你好，请介绍一下你自己。") + "你好！我是一个小型中文助手。<|im_end|>\n"
    ids = tokenizer.encode(sample).ids
    print(f"tokenizer saved: {tokenizer_path} (vocab={tokenizer.get_vocab_size()})")
    print(f"chat round-trip ({len(ids)} tokens): {tokenizer.decode(ids, skip_special_tokens=False)!r}")


if __name__ == "__main__":
    main()
