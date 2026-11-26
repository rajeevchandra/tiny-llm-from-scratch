import torch
import torch.nn.functional as F

from tinyllm import GPT, GPTConfig, manual_attention, sample_next_token

CFG = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_forward_shapes_and_initial_loss():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(0, 50, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, 50)
    # An untrained model is close to guessing uniformly: loss ~ ln(vocab_size)
    assert abs(loss.item() - torch.log(torch.tensor(50.0)).item()) < 0.5


def test_causal_future_tokens_do_not_change_past_predictions():
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    x = torch.randint(0, 50, (1, 10))
    y = x.clone()
    y[0, 7:] = (y[0, 7:] + 1) % 50
    a, _ = model(x)
    b, _ = model(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)
    assert not torch.allclose(a[0, 7:], b[0, 7:])


def test_manual_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    out, weights = manual_attention(q, k, v)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3, 5))
    assert weights[0, 0, 0, 1:].abs().sum() == 0  # first token sees only itself


def test_weight_tying():
    model = GPT(CFG)
    assert model.lm_head.weight is model.tok_emb.weight


def test_sampling_rules():
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
    assert sample_next_token(logits, temperature=0).item() == 1
    assert sample_next_token(logits, top_k=1).item() == 1
    for _ in range(20):
        assert sample_next_token(logits, top_k=2).item() in (1, 2)
        assert sample_next_token(logits, top_p=0.5).item() == 1  # token 1 alone holds > 50%


def test_generate_respects_length_and_block_size():
    model = GPT(CFG).eval()
    out = model.generate(torch.zeros(2, 1, dtype=torch.long), max_new_tokens=30)
    assert out.shape == (2, 31)
