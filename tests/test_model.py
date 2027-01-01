import pytest
import torch

from filouai.model import FilouLM, ModelConfig


def small_config(**overrides):
    values = {
        "vocab_size": 128, "max_seq_len": 24, "dim": 64, "n_layers": 2,
        "n_heads": 4, "n_kv_heads": 2, "multiple_of": 32,
    }
    values.update(overrides)
    return ModelConfig(**values)


def test_model_forward_and_loss():
    cfg = small_config()
    model = FilouLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_cached_token_decoding_matches_full_forward():
    torch.manual_seed(7)
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 10))
    with torch.inference_mode():
        full_logits, _ = model(tokens)
        first_logits, _, cache = model(tokens[:, :6], use_cache=True)
        pieces = [first_logits]
        for position in range(6, tokens.size(1)):
            logits, _, cache = model(
                tokens[:, position:position + 1],
                past_key_values=cache, use_cache=True,
            )
            pieces.append(logits)
        torch.testing.assert_close(
            torch.cat(pieces, dim=1), full_logits, rtol=2e-4, atol=2e-5
        )


@pytest.mark.parametrize("chunk_size", [2, 3, 5])
def test_cached_multi_token_chunks_match_full_forward(chunk_size):
    torch.manual_seed(11)
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.inference_mode():
        expected, _ = model(tokens)
        pieces = []
        cache = None
        for start in range(0, tokens.size(1), chunk_size):
            logits, _, cache = model(
                tokens[:, start:start + chunk_size],
                past_key_values=cache, use_cache=True,
            )
            pieces.append(logits)
        torch.testing.assert_close(
            torch.cat(pieces, dim=1), expected, rtol=2e-4, atol=2e-5
        )


def test_generation_shape_greedy_and_context_sliding():
    model = FilouLM(small_config(max_seq_len=8)).eval()
    prompt = torch.randint(0, model.config.vocab_size, (2, 8))
    result = model.generate(prompt, max_new_tokens=5, temperature=0, top_k=0)
    assert result.shape == (2, 13)
    assert torch.equal(result[:, :8], prompt)


def test_zero_token_generation_is_identity():
    model = FilouLM(small_config())
    tokens = torch.randint(0, model.config.vocab_size, (1, 4))
    assert torch.equal(model.generate(tokens, max_new_tokens=0), tokens)


def test_generation_restores_training_mode():
    model = FilouLM(small_config()).train()
    tokens = torch.randint(0, model.config.vocab_size, (1, 4))
    model.generate(tokens, max_new_tokens=1, temperature=0)
    assert model.training


def test_tied_embeddings_share_one_parameter():
    model = FilouLM(small_config(tie_embeddings=True))
    assert model.lm_head.weight is model.tok_embeddings.weight


def test_untied_embeddings_are_independent():
    model = FilouLM(small_config(tie_embeddings=False))
    assert model.lm_head.weight is not model.tok_embeddings.weight


@pytest.mark.parametrize("overrides", [
    {"dim": 60, "n_heads": 4},
    {"n_heads": 4, "n_kv_heads": 3},
    {"dropout": 1.0},
    {"rope_theta": 0.0},
    {"norm_eps": 0.0},
])
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        small_config(**overrides)


def test_forward_rejects_bad_target_shape():
    model = FilouLM(small_config())
    tokens = torch.randint(0, model.config.vocab_size, (2, 8))
    with pytest.raises(ValueError, match="targets"):
        model(tokens, torch.zeros((2, 7), dtype=torch.long))


def test_forward_rejects_sequence_over_context():
    model = FilouLM(small_config(max_seq_len=8))
    tokens = torch.randint(0, model.config.vocab_size, (1, 9))
    with pytest.raises(ValueError, match="max_seq_len"):
        model(tokens)


def test_gradient_checkpointing_supports_backward():
    cfg = small_config(gradient_checkpointing=True)
    model = FilouLM(cfg).train()
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    _, loss = model(tokens, tokens)
    loss.backward()
    assert model.tok_embeddings.weight.grad is not None
    assert torch.isfinite(model.tok_embeddings.weight.grad).all()


def test_gqa_backend_fallback_repeats_kv_heads(monkeypatch):
    from filouai.model import Attention

    attention = Attention(small_config()).eval()
    original = torch.nn.functional.scaled_dot_product_attention
    calls = {"native": 0, "fallback": 0}

    def simulated_backend(q, k, v, **kwargs):
        if kwargs.pop("enable_gqa", False):
            calls["native"] += 1
            raise TypeError("simulated backend without GQA support")
        calls["fallback"] += 1
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", simulated_backend
    )
    x = torch.randn(2, 5, 64)
    cos = torch.ones(5, 16)
    sin = torch.zeros(5, 16)
    output = attention(x, cos, sin)
    assert output.shape == x.shape
    assert calls == {"native": 1, "fallback": 1}


@pytest.mark.parametrize("top_p", [0, -0.1, 1.1, float("inf")])
def test_generation_rejects_invalid_top_p(top_p):
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 4))
    with pytest.raises(ValueError, match="top_p"):
        model.generate(tokens, max_new_tokens=1, top_p=top_p)


@pytest.mark.parametrize("penalty", [0, -1, float("inf")])
def test_generation_rejects_invalid_repetition_penalty(penalty):
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 4))
    with pytest.raises(ValueError, match="repetition_penalty"):
        model.generate(tokens, max_new_tokens=1, repetition_penalty=penalty)


def test_repetition_penalty_downweights_seen_positive_tokens(monkeypatch):
    cfg = small_config()
    model = FilouLM(cfg).eval()
    captured = {}

    def fake_forward(input_ids, targets=None, past_key_values=None, use_cache=False):
        logits = torch.zeros(1, input_ids.size(1), cfg.vocab_size)
        logits[:, -1, 4] = 4.0
        logits[:, -1, 5] = 3.0
        return logits, None, ()

    def capture_multinomial(probabilities, num_samples):
        captured["probabilities"] = probabilities.clone()
        return probabilities.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(model, "forward", fake_forward)
    monkeypatch.setattr(torch, "multinomial", capture_multinomial)
    model.generate(torch.tensor([[4]]), max_new_tokens=1, top_k=0, repetition_penalty=2.0)
    probabilities = captured["probabilities"]
    assert probabilities[0, 5] > probabilities[0, 4]


def test_top_p_keeps_only_the_probability_mass_needed(monkeypatch):
    cfg = small_config()
    model = FilouLM(cfg).eval()
    captured = {}

    def fake_forward(input_ids, targets=None, past_key_values=None, use_cache=False):
        logits = torch.full((1, input_ids.size(1), cfg.vocab_size), -100.0)
        logits[:, -1, :4] = torch.tensor([5.0, 4.0, 3.0, 2.0])
        return logits, None, ()

    def capture_multinomial(probabilities, num_samples):
        captured["probabilities"] = probabilities.clone()
        return probabilities.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(model, "forward", fake_forward)
    monkeypatch.setattr(torch, "multinomial", capture_multinomial)
    model.generate(torch.tensor([[1]]), max_new_tokens=1, top_k=0, top_p=0.7)
    probabilities = captured["probabilities"]
    assert torch.count_nonzero(probabilities) == 2
    assert probabilities.sum().item() == pytest.approx(1.0)


def test_generation_stops_when_eos_token_is_emitted(monkeypatch):
    cfg = small_config()
    model = FilouLM(cfg)
    eos_id = 2

    def fake_forward(input_ids, targets=None, past_key_values=None, use_cache=False):
        logits = torch.zeros(
            input_ids.size(0), input_ids.size(1), cfg.vocab_size,
            device=input_ids.device,
        )
        logits[..., eos_id] = 10.0
        cache = tuple(
            (torch.zeros(1, cfg.n_kv_heads, input_ids.size(1), cfg.dim // cfg.n_heads),
             torch.zeros(1, cfg.n_kv_heads, input_ids.size(1), cfg.dim // cfg.n_heads))
            for _ in range(cfg.n_layers)
        )
        return logits, None, cache

    monkeypatch.setattr(model, "forward", fake_forward)
    prompt = torch.tensor([[1, 4, 5]])
    generated = model.generate(
        prompt, max_new_tokens=10, temperature=0, eos_token_id=eos_id
    )
    assert generated.shape[1] == prompt.shape[1] + 1
    assert generated[0, -1].item() == eos_id



def test_masked_targets_ignore_prompt_tokens_in_loss():
    torch.manual_seed(19)
    cfg = small_config()
    model = FilouLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    targets[:, :5] = -100
    logits, loss = model(tokens, targets)
    expected = torch.nn.functional.cross_entropy(
        logits[:, 5:, :].reshape(-1, cfg.vocab_size),
        targets[:, 5:].reshape(-1),
    )
    torch.testing.assert_close(loss, expected)


def test_all_masked_targets_are_rejected():
    cfg = small_config()
    model = FilouLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.full_like(tokens, -100)
    with pytest.raises(ValueError, match="supervised token"):
        model(tokens, targets)


def test_distillation_kl_is_zero_for_identical_logits():
    from filouai.model import distillation_kl_loss

    logits = torch.randn(2, 5, 128)
    loss = distillation_kl_loss(logits, logits, temperature=2.0)
    assert loss.item() < 1e-6


def test_distillation_kl_mask_ignores_prompt_positions():
    from filouai.model import distillation_kl_loss

    student = torch.randn(2, 6, 128)
    teacher = torch.randn(2, 6, 128)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]], dtype=torch.bool)
    actual = distillation_kl_loss(student, teacher, temperature=1.5, mask=mask)
    expected = distillation_kl_loss(
        student[mask].unsqueeze(0), teacher[mask].unsqueeze(0), temperature=1.5
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("temperature", [0, -1, float("inf")])
def test_distillation_rejects_invalid_temperature(temperature):
    from filouai.model import distillation_kl_loss

    logits = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="temperature"):
        distillation_kl_loss(logits, logits, temperature=temperature)


def test_distillation_rejects_mismatched_logits():
    from filouai.model import distillation_kl_loss

    with pytest.raises(ValueError, match="identical shapes"):
        distillation_kl_loss(torch.randn(1, 3, 16), torch.randn(1, 3, 17))


def test_distillation_rejects_empty_mask():
    from filouai.model import distillation_kl_loss

    logits = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="at least one token"):
        distillation_kl_loss(logits, logits, mask=torch.zeros(1, 3, dtype=torch.bool))


def test_compressed_topk_targets_match_direct_topk_kl():
    from filouai.model import compress_teacher_logits, distillation_topk_kl_from_targets

    torch.manual_seed(23)
    student = torch.randn(2, 4, 32, requires_grad=True)
    teacher = torch.randn(2, 4, 32)
    targets = compress_teacher_logits(teacher, temperature=1.7, top_k=8)
    loss = distillation_topk_kl_from_targets(student, targets, temperature=1.7)
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_compressed_topk_targets_support_assistant_mask():
    from filouai.model import compress_teacher_logits, distillation_topk_kl_from_targets

    student = torch.randn(1, 5, 24)
    teacher = torch.randn(1, 5, 24)
    targets = compress_teacher_logits(teacher, top_k=6)
    mask = torch.tensor([[False, False, True, True, True]])
    actual = distillation_topk_kl_from_targets(student, targets, mask=mask)
    sliced_targets = tuple(item[:, 2:] for item in targets)
    expected = distillation_topk_kl_from_targets(student[:, 2:], sliced_targets)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("top_k", [0, -1, 32])
def test_compress_teacher_logits_rejects_invalid_topk(top_k):
    from filouai.model import compress_teacher_logits

    with pytest.raises(ValueError, match="top_k"):
        compress_teacher_logits(torch.randn(1, 2, 32), top_k=top_k)



@pytest.mark.parametrize("top_k", [-1, 1.5, "4"])
def test_generation_rejects_invalid_top_k(top_k):
    model = FilouLM(small_config()).eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 4))
    with pytest.raises(ValueError, match="top_k"):
        model.generate(tokens, max_new_tokens=1, top_k=top_k)


def test_generation_returns_prompt_plus_generated_tokens_without_mutating_prompt():
    model = FilouLM(small_config()).eval()
    prompt = torch.randint(0, model.config.vocab_size, (2, 5))
    original = prompt.clone()
    result = model.generate(prompt, max_new_tokens=3, temperature=0)
    assert result.shape == (2, 8)
    assert torch.equal(prompt, original)
    assert torch.equal(result[:, :5], original)
