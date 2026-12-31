import torch
from filouai.model import FilouLM, ModelConfig


def test_model_forward_and_loss():
    cfg = ModelConfig(vocab_size=128, max_seq_len=16, dim=64, n_layers=2,
                      n_heads=4, n_kv_heads=2, multiple_of=32)
    model = FilouLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_model_generation_shape():
    cfg = ModelConfig(vocab_size=64, max_seq_len=16, dim=64, n_layers=1,
                      n_heads=4, n_kv_heads=2, multiple_of=32)
    model = FilouLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 4))
    result = model.generate(prompt, max_new_tokens=3, top_k=10)
    assert result.shape == (1, 7)
