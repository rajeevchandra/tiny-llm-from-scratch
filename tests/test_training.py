import json
import random

import pytest

from tinyllm.checkpoint import load_model, load_tokenizer
from tinyllm.data import prepare_from_texts
from tinyllm.evaluate import distinct_n, perplexity, repetition_rate
from tinyllm.data import load_split
from tinyllm.generate import generate_text
from tinyllm.train import TrainConfig, get_lr, train

NAMES = ["Lily", "Tom", "Ben", "Mia"]
THINGS = ["ball", "cat", "tree", "cake"]


def story(rng):
    n, t = rng.choice(NAMES), rng.choice(THINGS)
    return f"{n} had a {t}. {n} loved the {t} very much. The end."


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = random.Random(0)
    root = tmp_path_factory.mktemp("run")
    meta = prepare_from_texts([story(rng) for _ in range(400)], [story(rng) for _ in range(50)],
                              root / "data", vocab_size=300)
    cfg = TrainConfig(data_dir=str(root / "data"), out_dir=str(root / "out"), n_layer=2, n_head=2, n_embd=32,
                      block_size=32, batch_size=16, max_iters=150, eval_interval=50, eval_iters=5,
                      warmup_iters=10, learning_rate=3e-3, dropout=0.0, device="cpu", log_interval=1000)
    return root, meta, cfg, train(cfg)


def test_prepare_writes_files(run):
    root, meta, _, _ = run
    for name in ("train.bin", "val.bin", "tokenizer.json", "meta.json"):
        assert (root / "data" / name).exists()
    assert meta["train_tokens"] > 0 and meta["val_tokens"] > 0


def test_training_reduces_loss(run):
    root, _, _, result = run
    rows = (root / "out" / "log.csv").read_text().strip().splitlines()[1:]
    first, last = float(rows[0].split(",")[2]), float(rows[-1].split(",")[2])
    assert last < first * 0.5, (first, last)
    assert result["best_val"] <= last + 1e-4  # log.csv rounds to 4 decimals


def test_checkpoint_generate_and_evaluate(run):
    root, _, _, _ = run
    model, ckpt = load_model(root / "out", "cpu")
    tok = load_tokenizer(root / "out")
    text = generate_text(model, tok, "Lily had a", max_new_tokens=20, temperature=0, top_k=None)[0]
    assert text.startswith("Lily had a")
    ppl = perplexity(model, load_split(root / "data", "val"), batch_size=4, max_batches=2)
    assert 1 < ppl["perplexity"] < 20


def test_resume_continues_from_last_checkpoint(run, capsys):
    _, _, cfg, _ = run
    cfg.max_iters = 160
    result = train(cfg)
    assert "Resumed" in capsys.readouterr().out
    assert result["iters"] == 160


def test_lr_schedule():
    cfg = TrainConfig(learning_rate=1.0, min_lr=0.1, warmup_iters=10, max_iters=110)
    assert get_lr(0, cfg) == pytest.approx(0.1)
    assert get_lr(9, cfg) == pytest.approx(1.0)
    assert get_lr(60, cfg) == pytest.approx(0.55)
    assert get_lr(200, cfg) == 0.1


def test_text_metrics():
    assert repetition_rate("a b c d a b c d a b c d") > 0.3
    assert repetition_rate("one two three four five six") == 0
    assert distinct_n(["a b", "a b"], 2) == 0.5
