import torch
from filouai.model import FilouLM, ModelConfig


def small_config(**overrides):
    values = dict(vocab_size=128, max_seq_len=24, dim=64, n_layers=2,
                  n_heads=4, n_kv_heads=2, multiple_of=32)
    values.update(overrides)
    return ModelConfig(**values)


def test_model_forward_and_loss():
    cfg = small_config()
    model = FilouLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_cached_decoding_matches_full_forward():
    torch.manual_seed(7)
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 10))
    with torch.inference_mode():
        full_logits, _ = model(tokens)
        first_logits, _, cache = model(tokens[:, :6], use_cache=True)
        pieces = [first_logits]
        for position in range(6, tokens.size(1)):
            logits, _, cache = model(tokens[:, position:position + 1],
                                     past_key_values=cache, use_cache=True)
            pieces.append(logits)
        cached_logits = torch.cat(pieces, dim=1)
    torch.testing.assert_close(cached_logits, full_logits, rtol=2e-4, atol=2e-5)


def test_model_generation_shape_and_greedy():
    model = FilouLM(small_config()).eval()
    prompt = torch.randint(0, model.config.vocab_size, (1, 4))
    result = model.generate(prompt, max_new_tokens=3, temperature=0, top_k=0)
    assert result.shape == (1, 7)


def test_tied_embeddings_share_one_parameter():
    model = FilouLM(small_config(tie_embeddings=True))
    assert model.lm_head.weight is model.tok_embeddings.weight


def test_invalid_odd_head_dimension_is_rejected():
    try:
        small_config(dim=60, n_heads=4)
    except ValueError as exc:
        assert "even" in str(exc)
    else:
        raise AssertionError("Expected invalid RoPE head dimension to fail")
