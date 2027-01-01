
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

pytest.importorskip("lm_eval")

from filouai.lm_eval_adapter import FilouLMEval  # noqa: E402
from filouai.model import FilouLM, ModelConfig  # noqa: E402


def make_checkpoint(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = ModelConfig(
        vocab_size=4, max_seq_len=8, dim=16, n_layers=1,
        n_heads=2, n_kv_heads=1, multiple_of=4,
    )
    model = FilouLM(config)
    checkpoint_path = tmp_path / "tiny.pt"
    torch.save({"config": config.__dict__, "model": model.state_dict()}, checkpoint_path)
    return checkpoint_path, tokenizer_path


def test_native_adapter_loads_checkpoint_and_tokenizer(tmp_path):
    checkpoint, tokenizer = make_checkpoint(tmp_path)
    model = FilouLMEval(str(checkpoint), str(tokenizer), device="cpu")
    assert model.eot_token_id == 2
    assert model.prefix_token_id == 1
    assert model.tok_encode("hello") == [3]
    assert model.model.parameter_count() > 0


def test_native_adapter_scores_continuations_and_rolling_text(tmp_path):
    checkpoint, tokenizer = make_checkpoint(tmp_path)
    model = FilouLMEval(str(checkpoint), str(tokenizer), device="cpu")
    score, greedy = model._score_ids([model.prefix_token_id], [3, 3])
    assert torch.isfinite(torch.tensor(score))
    assert isinstance(greedy, bool)
    request = SimpleNamespace(args=("hello hello",))
    rolling = model.loglikelihood_rolling([request])
    assert len(rolling) == 1
    assert torch.isfinite(torch.tensor(rolling[0]))


def test_stop_string_truncation_uses_first_occurrence():
    assert FilouLMEval._truncate_at_stop(
        "answerSTOPignoredEND", ["END", "STOP"]
    ) == "answer"


def test_native_adapter_rejects_missing_checkpoint(tmp_path):
    _, tokenizer = make_checkpoint(tmp_path)
    with pytest.raises(FileNotFoundError):
        FilouLMEval(str(tmp_path / "missing.pt"), str(tokenizer), device="cpu")
