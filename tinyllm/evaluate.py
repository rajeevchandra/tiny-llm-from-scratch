"""Evaluation: how good is the model?

Two kinds of measurement:

1. **Held-out loss / perplexity** - how well the model predicts text it never
   trained on. Lower is better. Perplexity = exp(loss) and can be read as "the
   model is as unsure as if it picked uniformly among this many tokens".
2. **Generation quality** - properties of text the model writes: diversity
   (distinct-n) and repetition. These catch problems loss alone misses, such as
   a model that loops "the cat the cat the cat".

    python -m tinyllm.evaluate --ckpt runs/tinystories-12m --data_dir data/tinystories
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_model, load_tokenizer
from .data import load_split
from .generate import generate_text

DEFAULT_PROMPTS = [
    "Once upon a time",
    "Lily wanted to",
    "The dog was sad because",
    "One day, Tom found a",
    "The little bird",
]


@torch.no_grad()
def perplexity(model, data: np.ndarray, batch_size: int = 16, max_batches: int | None = 50) -> dict:
    """Loss over consecutive, non-overlapping windows of ``data`` (deterministic,
    unlike the random batches used during training)."""
    model.eval()
    device = next(model.parameters()).device
    T = model.cfg.block_size
    n_windows = (len(data) - 1) // T
    if max_batches is not None:
        n_windows = min(n_windows, max_batches * batch_size)
    if n_windows == 0:
        raise ValueError("not enough tokens for one window")
    total, count = 0.0, 0
    for start in range(0, n_windows, batch_size):
        rows = range(start, min(start + batch_size, n_windows))
        x = torch.stack([torch.from_numpy(data[i * T : i * T + T].astype(np.int64)) for i in rows]).to(device)
        y = torch.stack([torch.from_numpy(data[i * T + 1 : i * T + T + 1].astype(np.int64)) for i in rows]).to(device)
        _, loss = model(x, y)
        total += loss.item() * len(rows)
        count += len(rows)
    loss = total / count
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": count * T}


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Share of word n-grams that are unique across all texts (0..1, higher = more varied)."""
    grams = [tuple(w[i : i + n]) for w in (t.split() for t in texts) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_rate(text: str, n: int = 4) -> float:
    """Share of word n-grams in one text that already appeared earlier in it (0 = no loops)."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def generation_report(model, tokenizer, prompts=DEFAULT_PROMPTS, temperature=0.8, top_k=50,
                      max_new_tokens=150, seed=0) -> dict:
    samples = []
    for i, prompt in enumerate(prompts):
        samples.append(generate_text(model, tokenizer, prompt, max_new_tokens, temperature, top_k, seed=seed + i)[0])
    return {
        "temperature": temperature,
        "distinct_1": distinct_n(samples, 1),
        "distinct_2": distinct_n(samples, 2),
        "repetition_4gram": float(np.mean([repetition_rate(s) for s in samples])),
        "avg_words": float(np.mean([len(s.split()) for s in samples])),
        "samples": dict(zip(prompts, samples)),
    }


def evaluate(ckpt: str | Path, data_dir: str | Path, prompts=DEFAULT_PROMPTS, device: str = "auto") -> dict:
    model, meta = load_model(ckpt, device)
    tokenizer = load_tokenizer(ckpt)
    return {
        "checkpoint": str(ckpt),
        "trained_iters": meta.get("iter"),
        "val": perplexity(model, load_split(data_dir, "val")),
        "generation": generation_report(model, tokenizer, prompts),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate one or more checkpoints.")
    p.add_argument("--ckpt", nargs="+", required=True, help="run directories or .pt files")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", help="write the full report to this JSON file")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    reports = [evaluate(c, a.data_dir, device=a.device) for c in a.ckpt]
    print(f"{'checkpoint':40s} {'val loss':>9s} {'ppl':>8s} {'distinct-2':>11s} {'repeat-4':>9s}")
    for r in reports:
        g = r["generation"]
        print(f"{r['checkpoint'][-40:]:40s} {r['val']['loss']:9.4f} {r['val']['perplexity']:8.2f} "
              f"{g['distinct_2']:11.3f} {g['repetition_4gram']:9.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(reports, indent=2))
        print(f"Report written to {a.out}")


if __name__ == "__main__":
    main()
