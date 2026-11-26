from tinyllm import BPETokenizer, CharTokenizer

TEXTS = ["Once upon a time there was a little cat.", "The cat liked to play in the sun.", "Lily saw a big red ball."] * 20


def test_char_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.vocab_size == len(set("hello world"))


def test_char_save_load(tmp_path):
    tok = CharTokenizer.from_text("abc")
    tok.save(tmp_path / "t.json")
    assert CharTokenizer.load(tmp_path / "t.json").encode("cab") == tok.encode("cab")


def test_bpe_roundtrip_and_compression(tmp_path):
    tok = BPETokenizer.train(TEXTS, vocab_size=300)
    text = "The little cat saw a ball."
    assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode(text)) < len(text)  # BPE merges characters into bigger pieces
    tok.save(tmp_path / "tok.json")
    assert BPETokenizer.load(tmp_path / "tok.json").encode(text) == tok.encode(text)


def test_bpe_handles_unseen_characters():
    tok = BPETokenizer.train(TEXTS, vocab_size=300)
    assert tok.decode(tok.encode("café 🙂")) == "café 🙂"  # byte-level: nothing is unknown
