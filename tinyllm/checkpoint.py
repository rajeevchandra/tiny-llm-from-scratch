"""Saving and loading model checkpoints.

A run directory is self-contained, so you can copy it anywhere (or keep it on
Google Drive) and still load the model::

    out_dir/
        best.pt          weights with the lowest validation loss so far
        last.pt          latest weights + optimizer state (used to resume)
        tokenizer.json   copy of the tokenizer the model was trained with
        log.csv          loss curve
"""

from __future__ import annotations

from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def pick_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: str | Path, model: GPT, optimizer=None, **extra) -> None:
    state = {"model_config": model.cfg.to_dict(), "model": model.state_dict(), **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # write-then-rename: a crash never leaves a half-written checkpoint


def load_model(path: str | Path, device: str | torch.device = "auto") -> tuple[GPT, dict]:
    """Load a checkpoint. Accepts a ``.pt`` file or a run directory (uses best.pt)."""
    path = Path(path)
    if path.is_dir():
        path = path / "best.pt"
    device = pick_device(device) if isinstance(device, str) else device
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def load_tokenizer(run_or_data_dir: str | Path) -> BPETokenizer:
    path = Path(run_or_data_dir)
    if path.suffix == ".pt":
        path = path.parent
    return BPETokenizer.load(path / "tokenizer.json")
