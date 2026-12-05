#!/usr/bin/env python3
"""Prepare MiniMind Chinese pretrain + SFT datasets and a Qwen2-compatible BPE tokenizer.

Downloads (streams) ``pretrain_hq.jsonl`` and ``sft_mini_512.jsonl`` from
``jingyaogong/minimind_dataset`` (or reads local ``.jsonl`` files) and builds:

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


def iter_jsonl_lines(local_path: Path | None, url: str):
    if local_path is not None:
        with open(local_path, "rb") as f:
            for line in f:
                yield line
        return

    curl = shutil.which("curl")
    if curl is not None:
        proc = subprocess.Popen(
            [
                curl,
                "-fSL",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "-A",
                "q1-npu-qwen3-data/2.0",
                url,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        assert proc.stderr is not None
        got_any = False
        try:
            for line in proc.stdout:
                got_any = True
                yield line
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            err = proc.stderr.read().decode("utf-8", errors="replace").strip()
            proc.stderr.close()
        if not got_any and proc.returncode not in (0, None):
            raise RuntimeError(f"curl failed for {url}: {err}")
        return

    req = urllib.request.Request(url, headers={"User-Agent": "q1-npu-qwen3-data/2.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            yield line


def load_pretrain_docs(local_path: Path | None, url: str, limit: int):
    docs = []
    for raw in iter_jsonl_lines(local_path, url):
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        text = clean_pretrain_text(rec.get("text") or rec.get("story_zh") or "")
        if len(text) < 20:
            continue
        docs.append(text)
        if len(docs) % 20000 == 0:
            print(f"[pretrain] loaded {len(docs)} docs", flush=True)
        if limit > 0 and len(docs) >= limit:
            break
    return docs


def load_sft_conversations(local_path: Path | None, url: str, limit: int):
    convs = []
    for raw in iter_jsonl_lines(local_path, url):
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        turns = rec.get("conversations")
        if not isinstance(turns, list) or len(turns) < 2:
            continue
        pairs = []
        i = 0
        while i + 1 < len(turns):
            u = turns[i]
            a = turns[i + 1]
            if (
                isinstance(u, dict)
                and isinstance(a, dict)
                and u.get("role") == "user"
                and a.get("role") == "assistant"
            ):
                uc = (u.get("content") or "").strip()
                ac = (a.get("content") or "").strip()
                if uc and ac:
                    pairs.append((uc, ac))
                i += 2
            else:
                i += 1
        if not pairs:
            continue
        convs.append(pairs)
        if len(convs) % 20000 == 0:
            print(f"[sft] loaded {len(convs)} conversations", flush=True)
        if limit > 0 and len(convs) >= limit:
            break
    return convs


def build_tokenizer(texts, vocab_size: int) -> Tokenizer:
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


def encode_pretrain(tokenizer: Tokenizer, docs) -> np.ndarray:
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise RuntimeError("tokenizer is missing <|endoftext|>")
    ids = array("H")
    for idx, text in enumerate(docs):
        ids.extend(tokenizer.encode(text).ids)
        ids.append(eos_id)
        if (idx + 1) % 50000 == 0:
            print(f"[pretrain] tokenized {idx + 1} docs -> {len(ids)} tokens", flush=True)
    return np.asarray(ids, dtype="<u2")


def encode_sft(tokenizer: Tokenizer, convs, max_tokens: int):
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    if im_end_id is None:
        raise RuntimeError("tokenizer is missing <|im_end|>")
    newline_ids = tokenizer.encode("\n").ids

    all_tokens = array("H")
    all_masks = array("B")
    offsets = array("I", [0])
    kept = 0
    dropped = 0

    def flush(seq_tokens, seq_masks):
        nonlocal kept
        if len(seq_tokens) >= 8 and sum(seq_masks) > 0:
            all_tokens.extend(seq_tokens)
            all_masks.extend(seq_masks)
            offsets.append(len(all_tokens))
            kept += 1

    for idx, pairs in enumerate(convs):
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
                flush(seq_tokens, seq_masks)
                seq_tokens = []
                seq_masks = []
            seq_tokens.extend(turn_tokens)
            seq_masks.extend(turn_masks)

        flush(seq_tokens, seq_masks)
        if (idx + 1) % 50000 == 0:
            print(
                f"[sft] tokenized {idx + 1} convs -> kept {kept} samples, {len(all_tokens)} tokens",
                flush=True,
            )

    return (
        np.asarray(all_tokens, dtype="<u2"),
        np.asarray(all_masks, dtype=np.uint8),
        np.asarray(offsets, dtype="<u4"),
        kept,
        dropped,
    )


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
    parser.add_argument("--pretrain-file", type=Path, default=None)
    parser.add_argument("--sft-file", type=Path, default=None)
    parser.add_argument("--pretrain-docs", type=int, default=200000)
    parser.add_argument("--sft-convs", type=int, default=100000)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=6400)
    parser.add_argument("--tokenizer", type=Path, default=None, help="Reuse an existing tokenizer.json")
    parser.add_argument("--tokenizer-sample", type=int, default=60000)
    parser.add_argument("--max-sft-tokens", type=int, default=384)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    if args.hf_endpoint:
        endpoint = args.hf_endpoint.rstrip("/")
        pretrain_url = f"{endpoint}/datasets/{HF_REPO}/resolve/main/pretrain_t2t_mini.jsonl"
        sft_url = f"{endpoint}/datasets/{HF_REPO}/resolve/main/sft_t2t_mini.jsonl"
    elif args.mirror or args.source == "mirror":
        pretrain_url = f"https://hf-mirror.com/datasets/{HF_REPO}/resolve/main/pretrain_t2t_mini.jsonl"
        sft_url = f"https://hf-mirror.com/datasets/{HF_REPO}/resolve/main/sft_t2t_mini.jsonl"
    elif args.source == "modelscope":
        pretrain_url = f"https://www.modelscope.cn/datasets/{MS_REPO}/resolve/master/pretrain_t2t_mini.jsonl"
        sft_url = f"https://www.modelscope.cn/datasets/{MS_REPO}/resolve/master/sft_t2t_mini.jsonl"
    else:
        pretrain_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/pretrain_t2t_mini.jsonl"
        sft_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/sft_t2t_mini.jsonl"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    pretrain_docs = []
    if not args.skip_pretrain:
        src = str(args.pretrain_file) if args.pretrain_file else pretrain_url
        print(f"loading up to {args.pretrain_docs} pretrain docs from {src}", flush=True)
        pretrain_docs = load_pretrain_docs(args.pretrain_file, pretrain_url, args.pretrain_docs)
        if len(pretrain_docs) < 100:
            raise RuntimeError(f"too few pretrain docs loaded: {len(pretrain_docs)}")
        print(
            f"[pretrain] {len(pretrain_docs)} docs, "
            f"{sum(map(len, pretrain_docs)) / 1e6:.1f}M chars",
            flush=True,
        )

    sft_convs = []
    if not args.skip_sft:
        src = str(args.sft_file) if args.sft_file else sft_url
        print(f"loading up to {args.sft_convs} SFT conversations from {src}", flush=True)
        sft_convs = load_sft_conversations(args.sft_file, sft_url, args.sft_convs)
        if len(sft_convs) < 100:
            raise RuntimeError(f"too few SFT conversations loaded: {len(sft_convs)}")
        print(f"[sft] {len(sft_convs)} conversations loaded", flush=True)

    tokenizer_path = args.out_dir / "tokenizer.json"
    if args.tokenizer is not None:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer_path.write_text(tokenizer.to_str(), encoding="utf-8")
        print(f"reused tokenizer from {args.tokenizer} (vocab={tokenizer.get_vocab_size()})", flush=True)
    else:
        corpus = list(pretrain_docs)
        for pairs in sft_convs[: min(len(sft_convs), 30000)]:
            for u, a in pairs:
                corpus.append(u + "\n" + a)
        if not corpus:
            raise RuntimeError("no texts available to train tokenizer")
        if args.tokenizer_sample and len(corpus) > args.tokenizer_sample:
            corpus = rng.sample(corpus, args.tokenizer_sample)
        print(f"training BPE vocab={args.vocab_size} on {len(corpus)} samples", flush=True)
        tokenizer = build_tokenizer(corpus, args.vocab_size)
        tokenizer_path.write_text(tokenizer.to_str(), encoding="utf-8")

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "eos_id": tokenizer.token_to_id("<|endoftext|>"),
        "im_start_id": tokenizer.token_to_id("<|im_start|>"),
        "im_end_id": tokenizer.token_to_id("<|im_end|>"),
    }

    if pretrain_docs:
        rng.shuffle(pretrain_docs)
        val_n = max(50, int(len(pretrain_docs) * args.val_ratio))
        val_docs = pretrain_docs[:val_n]
        train_docs = pretrain_docs[val_n:]
        train_ids = encode_pretrain(tokenizer, train_docs)
        val_ids = encode_pretrain(tokenizer, val_docs)
        train_ids.tofile(args.out_dir / "pretrain_train.bin")
        val_ids.tofile(args.out_dir / "pretrain_val.bin")
        meta["pretrain_train_tokens"] = int(len(train_ids))
        meta["pretrain_val_tokens"] = int(len(val_ids))
        print(
            f"[pretrain] saved train={len(train_ids)} tokens, val={len(val_ids)} tokens",
            flush=True,
        )

    if sft_convs:
        rng.shuffle(sft_convs)
        val_n = max(50, int(len(sft_convs) * args.val_ratio))
        val_convs = sft_convs[:val_n]
        train_convs = sft_convs[val_n:]
        tr_tok, tr_msk, tr_off, tr_kept, tr_drop = encode_sft(
            tokenizer, train_convs, args.max_sft_tokens
        )
        va_tok, va_msk, va_off, va_kept, va_drop = encode_sft(
            tokenizer, val_convs, args.max_sft_tokens
        )
        tr_tok.tofile(args.out_dir / "sft_train_tokens.bin")
        tr_msk.tofile(args.out_dir / "sft_train_mask.bin")
        tr_off.tofile(args.out_dir / "sft_train_offsets.bin")
        va_tok.tofile(args.out_dir / "sft_val_tokens.bin")
        va_msk.tofile(args.out_dir / "sft_val_mask.bin")
        va_off.tofile(args.out_dir / "sft_val_offsets.bin")
        meta["sft_train_convs"] = int(tr_kept)
        meta["sft_train_tokens"] = int(len(tr_tok))
        meta["sft_val_convs"] = int(va_kept)
        meta["sft_val_tokens"] = int(len(va_tok))
        print(
            f"[sft] saved train={tr_kept} convs ({len(tr_tok)} tokens, dropped {tr_drop}), "
            f"val={va_kept} convs ({len(va_tok)} tokens, dropped {va_drop})",
            flush=True,
        )

    (args.out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sample = format_chat_prompt("你好，请介绍一下你自己。") + "你好！我是一个小型中文助手。<|im_end|>\n"
    ids = tokenizer.encode(sample).ids
    print(f"tokenizer saved: {tokenizer_path} (vocab={tokenizer.get_vocab_size()})")
    print(f"chat round-trip ({len(ids)} tokens): {tokenizer.decode(ids, skip_special_tokens=False)!r}")


if __name__ == "__main__":
    main()
