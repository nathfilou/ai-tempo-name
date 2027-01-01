import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from scripts.train_tokenizer import iter_training_text, main


def test_jsonl_iterator_extracts_only_text(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"text": "Bonjour tout le monde", "language": "fr"}) + "\\n"
        + json.dumps({"text": "Hello world", "language": "en"}) + "\\n",
        encoding="utf-8",
    )
    assert list(iter_training_text([path])) == ["Bonjour tout le monde", "Hello world"]


def test_jsonl_iterator_rejects_missing_text(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"content":"not the expected field"}\\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'text'"):
        list(iter_training_text([path]))


def test_tokenizer_can_train_from_curated_jsonl(tmp_path, monkeypatch):
    path = tmp_path / "corpus.jsonl"
    text = ("Le langage français contient des mots utiles et des phrases complètes. "
            "The English language contains useful words and complete sentences. ") * 20
    path.write_text(json.dumps({"text": text}) + "\\n", encoding="utf-8")
    output = tmp_path / "tokenizer.json"
    monkeypatch.setattr("sys.argv", [
        "train_tokenizer.py", "--files", str(path), "--output", str(output),
        "--vocab-size", "300",
    ])
    main()
    tokenizer = Tokenizer.from_file(str(output))
    assert tokenizer.token_to_id("[BOS]") is not None
    assert tokenizer.token_to_id("[EOS]") is not None
    assert tokenizer.get_vocab_size() >= 260
