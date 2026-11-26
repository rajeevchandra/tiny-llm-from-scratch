"""Text generation (inference).

    python -m tinyllm.generate --ckpt runs/tinystories-12m --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse

import torch

from .checkpoint import load_model, load_tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = None,
    num_samples: int = 1,
    seed: int | None = None,
    stop_at_eos: bool = True,
) -> list[str]:
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt) or [tokenizer.eos_id]  # an empty prompt starts a fresh story
    idx = torch.tensor([ids] * num_samples, dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens, temperature, top_k, top_p, eos_id=tokenizer.eos_id if stop_at_eos else None
    )
    texts = []
    for row in out.tolist():
        if stop_at_eos and tokenizer.eos_id in row[len(ids):]:
            row = row[: len(ids) + row[len(ids):].index(tokenizer.eos_id)]
        texts.append(tokenizer.decode(row).replace("<|endoftext|>", ""))
    return texts


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained checkpoint.")
    p.add_argument("--ckpt", required=True, help="run directory or .pt file")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    model, _ = load_model(a.ckpt, a.device)
    tokenizer = load_tokenizer(a.ckpt)
    for i, text in enumerate(
        generate_text(model, tokenizer, a.prompt, a.max_new_tokens, a.temperature, a.top_k, a.top_p,
                      a.num_samples, a.seed)
    ):
        print(f"--- sample {i + 1} ---\n{text}\n")


if __name__ == "__main__":
    main()
