"""tinyllm - build, train, run and evaluate a small language model from scratch."""

from .model import GPT, GPTConfig, manual_attention, sample_next_token
from .tokenizer import BPETokenizer, CharTokenizer

__version__ = "0.1.0"
__all__ = ["GPT", "GPTConfig", "BPETokenizer", "CharTokenizer", "manual_attention", "sample_next_token"]
