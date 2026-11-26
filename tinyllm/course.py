"""Helpers that let every lesson notebook run on its own.

Lessons build on each other (data -> model -> training -> inference ->
evaluation), but you should be able to open any notebook and press
"Run all". These helpers create whatever an earlier lesson would have made,
skipping the work if it already exists (for example on your Google Drive).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .data import prepare_tinystories
from .train import TrainConfig, train

# QUICK mode: tiny settings that finish in a couple of minutes, even on CPU.
QUICK = os.environ.get("TINYLLM_QUICK", "0") == "1"

FULL_DATA = {"num_train": 200_000, "num_val": 5_000, "vocab_size": 4096}
QUICK_DATA = {"num_train": 2_000, "num_val": 200, "vocab_size": 1024}

FULL_MODEL = {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256, "batch_size": 32,
              "max_iters": 5000, "eval_interval": 250}
QUICK_MODEL = {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128, "batch_size": 16, "dropout": 0.0,
               "max_iters": 600, "learning_rate": 2e-3, "warmup_iters": 50, "eval_interval": 100,
               "eval_iters": 10, "log_interval": 100}


def in_colab() -> bool:
    return "google.colab" in sys.modules


def workspace(use_drive: bool = True) -> Path:
    """Where datasets and checkpoints live. On Colab this is your Google Drive, so
    nothing is lost when the session ends."""
    if in_colab() and use_drive:
        from google.colab import drive

        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive/tiny-llm-from-scratch")
    else:
        root = Path("workspace")
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_dir(root: Path) -> Path:
    return root / ("data/tinystories-quick" if QUICK else "data/tinystories")


def run_dir(root: Path) -> Path:
    return root / ("runs/tinystories-quick" if QUICK else "runs/tinystories-12m")


def ensure_data(root: Path) -> Path:
    """Run lesson 2's data preparation if it has not been done yet."""
    d = data_dir(root)
    prepare_tinystories(d, **(QUICK_DATA if QUICK else FULL_DATA))
    return d


def ensure_checkpoint(root: Path) -> Path:
    """Return a trained run directory, training one (lesson 4) if none exists."""
    out = run_dir(root)
    if (out / "best.pt").exists():
        print(f"Using trained model in {out}")
        return out
    print("No trained model found - training one now (this is what lesson 4 does).")
    train(TrainConfig(data_dir=str(ensure_data(root)), out_dir=str(out), **(QUICK_MODEL if QUICK else FULL_MODEL)))
    return out
