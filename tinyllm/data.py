"""Dataset preparation and batching.

``prepare_tinystories`` downloads TinyStories, trains a BPE tokenizer on it and
writes every token to two flat binary files::

    data_dir/
        train.bin        uint16 token ids, all training stories back to back
        val.bin          same for the held-out validation stories
        tokenizer.json   the trained tokenizer
        meta.json        vocab size, token counts, settings used

Training then reads random windows straight from those files with
``numpy.memmap``, so the dataset never has to fit in RAM.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .tokenizer import BPETokenizer

TINYSTORIES = "roneneldan/TinyStories"


def load_tinystories(split: str, num_stories: int) -> list[str]:
    """Stream the first ``num_stories`` stories of a split (no full download)."""
    from datasets import load_dataset

    stream = load_dataset(TINYSTORIES, split=split, streaming=True)
    stories = []
    for row in stream:
        text = row["text"].strip()
        if text:
            stories.append(text)
        if len(stories) >= num_stories:
            break
    return stories


def encode_to_file(tokenizer: BPETokenizer, texts: list[str], path: Path, chunk: int = 2000) -> int:
    """Encode texts (each followed by the end-of-text token) into a uint16 file."""
    if tokenizer.vocab_size > 2**16:
        raise ValueError("uint16 storage needs vocab_size <= 65536")
    parts = []
    for start in range(0, len(texts), chunk):
        for ids in tokenizer.encode_batch(texts[start : start + chunk]):
            parts.append(np.asarray(ids + [tokenizer.eos_id], dtype=np.uint16))
    tokens = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    tokens.tofile(path)
    return int(tokens.size)


def prepare_from_texts(
    train_texts: list[str],
    val_texts: list[str],
    data_dir: str | Path,
    vocab_size: int = 4096,
    source: str = "custom",
) -> dict:
    """Train a tokenizer on ``train_texts`` and write the binary dataset."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.train(train_texts, vocab_size=vocab_size)
    tokenizer.save(data_dir / "tokenizer.json")

    meta = {
        "source": source,
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "train_docs": len(train_texts),
        "val_docs": len(val_texts),
        "train_tokens": encode_to_file(tokenizer, train_texts, data_dir / "train.bin"),
        "val_tokens": encode_to_file(tokenizer, val_texts, data_dir / "val.bin"),
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def prepare_tinystories(
    data_dir: str | Path,
    num_train: int = 200_000,
    num_val: int = 5_000,
    vocab_size: int = 4096,
) -> dict:
    """Download TinyStories and build the training files. Skips work if already done."""
    data_dir = Path(data_dir)
    meta_path = data_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("train_docs") == num_train and meta.get("vocab_size") == vocab_size:
            print(f"Dataset already prepared in {data_dir}")
            return meta

    print(f"Downloading {num_train:,} training + {num_val:,} validation stories...")
    train = load_tinystories("train", num_train)
    val = load_tinystories("validation", num_val)
    print("Training tokenizer and encoding (takes a few minutes for 200k stories)...")
    meta = prepare_from_texts(train, val, data_dir, vocab_size, source=TINYSTORIES)
    print(f"Done: {meta['train_tokens']:,} train tokens, {meta['val_tokens']:,} val tokens")
    return meta


def load_split(data_dir: str | Path, split: str) -> np.memmap:
    return np.memmap(Path(data_dir) / f"{split}.bin", dtype=np.uint16, mode="r")


def get_batch(
    data: np.ndarray, block_size: int, batch_size: int, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick ``batch_size`` random windows. ``y`` is ``x`` shifted left by one token:
    at every position the model must predict the *next* token."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if torch.device(device).type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)
