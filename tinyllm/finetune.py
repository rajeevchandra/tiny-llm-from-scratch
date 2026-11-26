"""Fine-tuning a small *pretrained* model with LoRA.

Training from scratch (lessons 1-6) shows how models learn language. In practice
you usually start from a pretrained model and teach it something specific.
LoRA (Low-Rank Adaptation) freezes the original weights and trains small extra
matrices instead - typically well under 1% of the parameters - so it fits on a
free Colab GPU.

    pip install -r requirements-finetune.txt
    python -m tinyllm.finetune --out_dir runs/lora-orbit-coffee
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "### Question:\n{question}\n\n### Answer:\n"


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_example(tokenizer, question: str, answer: str, max_len: int = 256) -> dict:
    """Token ids for prompt + answer. Labels are -100 on the prompt, so the loss
    only rewards predicting the *answer* tokens."""
    prompt_ids = tokenizer(PROMPT.format(question=question), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate(examples: list[dict], pad_id: int) -> dict:
    width = max(len(e["input_ids"]) for e in examples)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for e in examples:
        pad = width - len(e["input_ids"])
        batch["input_ids"].append(e["input_ids"] + [pad_id] * pad)
        batch["labels"].append(e["labels"] + [-100] * pad)
        batch["attention_mask"].append([1] * len(e["input_ids"]) + [0] * pad)
    return {k: torch.tensor(v) for k, v in batch.items()}


def load_base_model(name: str = DEFAULT_BASE_MODEL, device: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name).to(device)
    return model, tokenizer


def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05,
             target_modules=("q_proj", "k_proj", "v_proj", "o_proj")):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=list(target_modules), task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def trainable_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


@torch.no_grad()
def heldout_loss(model, tokenizer, items: list[dict], batch_size: int = 8) -> float:
    model.eval()
    device = next(model.parameters()).device
    total, n = 0.0, 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        batch = collate([build_example(tokenizer, x["question"], x["answer"]) for x in chunk], tokenizer.pad_token_id)
        out = model(**{k: v.to(device) for k, v in batch.items()})
        total += out.loss.item() * len(chunk)
        n += len(chunk)
    return total / n


@torch.no_grad()
def answer_question(model, tokenizer, question: str, max_new_tokens: int = 60) -> str:
    model.eval()
    device = next(model.parameters()).device
    inputs = tokenizer(PROMPT.format(question=question), return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("### Question")[0].strip()  # base models sometimes start a new question


def keyword_accuracy(model, tokenizer, items: list[dict]) -> tuple[float, list[dict]]:
    """An answer counts as correct if it contains every expected keyword (case-insensitive)."""
    results = []
    for x in items:
        answer = answer_question(model, tokenizer, x["question"])
        ok = all(k.lower() in answer.lower() for k in x["keywords"])
        results.append({"question": x["question"], "answer": answer, "expected": x["keywords"], "correct": ok})
    return sum(r["correct"] for r in results) / len(results), results


def train_lora(model, tokenizer, items: list[dict], epochs: int = 8, lr: float = 1e-3,
               batch_size: int = 8, seed: int = 0) -> list[float]:
    """Plain PyTorch training loop - the same shape as lesson 4, on a pretrained model."""
    random.seed(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    examples = [build_example(tokenizer, x["question"], x["answer"]) for x in items]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = epochs * math.ceil(len(examples) / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1 - s / steps)
    history = []
    model.train()
    for epoch in range(epochs):
        random.shuffle(examples)
        epoch_loss = 0.0
        for i in range(0, len(examples), batch_size):
            batch = collate(examples[i : i + batch_size], tokenizer.pad_token_id)
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            epoch_loss += loss.item() * len(batch["input_ids"])
        history.append(epoch_loss / len(examples))
        print(f"epoch {epoch + 1}/{epochs} | train loss {history[-1]:.4f}")
    return history


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA fine-tune a small pretrained model on Q&A pairs.")
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--train", default="data/faq/train.jsonl")
    p.add_argument("--test", default="data/faq/test.jsonl")
    p.add_argument("--out_dir", default="runs/lora-orbit-coffee")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=16)
    a = p.parse_args()

    model, tokenizer = load_base_model(a.model)
    train_items, test_items = load_jsonl(a.train), load_jsonl(a.test)
    before = {"loss": heldout_loss(model, tokenizer, test_items), "accuracy": keyword_accuracy(model, tokenizer, test_items)[0]}
    model = add_lora(model, r=a.rank, alpha=2 * a.rank)
    t, total = trainable_params(model)
    print(f"Training {t:,} of {total:,} parameters ({100 * t / total:.2f}%)")
    train_lora(model, tokenizer, train_items, a.epochs, a.lr)
    acc, results = keyword_accuracy(model, tokenizer, test_items)
    after = {"loss": heldout_loss(model, tokenizer, test_items), "accuracy": acc}
    print(f"Held-out loss {before['loss']:.3f} -> {after['loss']:.3f} | "
          f"keyword accuracy {before['accuracy']:.0%} -> {after['accuracy']:.0%}")
    model.save_pretrained(a.out_dir)
    Path(a.out_dir, "eval.json").write_text(json.dumps({"before": before, "after": after, "answers": results}, indent=2))
    print(f"Adapter saved to {a.out_dir}")


if __name__ == "__main__":
    main()
