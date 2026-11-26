"""Training loop.

Run from the command line::

    python -m tinyllm.train --config configs/tinystories-12m.json
    python -m tinyllm.train --config configs/tinystories-12m.json --max_iters 200   # override any field

or from Python / a notebook::

    from tinyllm.train import TrainConfig, train
    train(TrainConfig(data_dir="data/tinystories", out_dir="runs/my-run"))
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from .checkpoint import pick_device, save_checkpoint
from .data import get_batch, load_split
from .model import GPT, GPTConfig


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "runs/tinystories-12m"
    # model size
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    dropout: float = 0.1
    # optimisation
    batch_size: int = 32
    grad_accum_steps: int = 1  # >1 simulates a bigger batch when memory is short
    max_iters: int = 5000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # evaluation and logging
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 50
    # system
    device: str = "auto"
    seed: int = 1337
    resume: bool = True  # continue from out_dir/last.pt if it exists
    compile: bool = False  # torch.compile: faster on recent GPUs, slow to start


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay from learning_rate down to min_lr."""
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if it >= cfg.max_iters:
        return cfg.min_lr
    progress = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.learning_rate - cfg.min_lr)


def configure_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    # Weight decay on matrices only; not on biases, LayerNorm weights or embeddings' 1-D params.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict, cfg: TrainConfig, device, autocast) -> dict[str, float]:
    """Average loss over ``eval_iters`` random batches of each split."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for i in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, device)
            with autocast:
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(cfg.data_dir) / "meta.json").read_text())
    shutil.copy(Path(cfg.data_dir) / "tokenizer.json", out_dir / "tokenizer.json")
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    splits = {"train": load_split(cfg.data_dir, "train"), "val": load_split(cfg.data_dir, "val")}

    model_cfg = GPTConfig(
        vocab_size=meta["vocab_size"], block_size=cfg.block_size, n_layer=cfg.n_layer,
        n_head=cfg.n_head, n_embd=cfg.n_embd, dropout=cfg.dropout,
    )
    model = GPT(model_cfg).to(device)
    optimizer = configure_optimizer(model, cfg)

    # Mixed precision on GPU: bfloat16 where supported (A100, L4), float16 otherwise (T4).
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    autocast = torch.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_iter, best_val = 0, float("inf")
    last_path = out_dir / "last.pt"
    if cfg.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        print(f"Resumed from {last_path} at iter {start_iter}")

    train_model = torch.compile(model) if cfg.compile else model
    print(f"Model: {model.num_params() / 1e6:.2f}M parameters | device: {device} | "
          f"tokens per step: {cfg.batch_size * cfg.block_size * cfg.grad_accum_steps:,}")

    log_path = out_dir / "log.csv"
    new_log = not log_path.exists() or start_iter == 0
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s"])

    t0 = time.time()
    losses = {}
    it = start_iter
    x, y = get_batch(splits["train"], cfg.block_size, cfg.batch_size, device)
    try:
        for it in range(start_iter, cfg.max_iters + 1):
            lr = get_lr(it, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if it % cfg.eval_interval == 0 or it == cfg.max_iters:
                losses = estimate_loss(model, splits, cfg, device, autocast)
                elapsed = time.time() - t0
                print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                      f"lr {lr:.2e} | {elapsed:.0f}s")
                log.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.6f}", f"{elapsed:.1f}"])
                log_file.flush()
                extra = {"iter": it, "best_val": min(best_val, losses["val"]), "train_config": asdict(cfg)}
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    save_checkpoint(out_dir / "best.pt", model, **extra)
                save_checkpoint(last_path, model, optimizer, **extra)
            if it == cfg.max_iters:
                break

            # One optimisation step (optionally accumulated over several micro-batches).
            for _ in range(cfg.grad_accum_steps):
                with autocast:
                    _, loss = train_model(x, y)
                    loss = loss / cfg.grad_accum_steps
                x, y = get_batch(splits["train"], cfg.block_size, cfg.batch_size, device)  # prefetch next
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if it % cfg.log_interval == 0:
                print(f"iter {it:5d} | loss {loss.item() * cfg.grad_accum_steps:.4f}")
    finally:
        log_file.close()

    return {"iters": it, "best_val": best_val, "final": losses, "out_dir": str(out_dir)}


def _parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a tiny GPT.")
    parser.add_argument("--config", help="JSON file with TrainConfig fields")
    for f in fields(TrainConfig):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type in (bool, "bool") else type(f.default)
        parser.add_argument(f"--{f.name}", type=kind, default=None)
    args = vars(parser.parse_args())
    values = json.loads(Path(args.pop("config")).read_text()) if args.get("config") else {}
    values.update({k: v for k, v in args.items() if v is not None})
    return TrainConfig(**values)


if __name__ == "__main__":
    print(train(_parse_args()))
