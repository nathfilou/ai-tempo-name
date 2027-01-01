import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from scripts.prepare_data import main


def make_tokenizer(path: Path):
    tokenizer = Tokenizer(models.WordLevel(
        {"[UNK]": 0, "[EOS]": 1, "alpha": 2, "beta": 3, "gamma": 4,
         "delta": 5, "epsilon": 6, "zeta": 7, "theta": 8, "iota": 9},
        unk_token="[UNK]",
    ))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))


def run(monkeypatch, args):
    monkeypatch.setattr("sys.argv", ["prepare_data.py", *map(str, args)])
    main()


def test_explicit_splits_are_preserved_and_manifested(tmp_path, monkeypatch):
    tokenizer, train, val = (tmp_path / name for name in
                             ("tokenizer.json", "train.txt", "val.txt"))
    make_tokenizer(tokenizer)
    train.write_text("alpha beta\n\ngamma delta", encoding="utf-8")
    val.write_text("epsilon zeta", encoding="utf-8")
    output = tmp_path / "out"
    run(monkeypatch, ["--train-input", train, "--val-input", val,
                      "--tokenizer", tokenizer, "--output-dir", output])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_method"] == "explicit_files"
    assert manifest["partitions"]["train"]["documents"] == 2
    assert manifest["partitions"]["validation"]["documents"] == 1
    assert manifest["tokenizer"]["sha256"]
    assert manifest["partitions"]["train"]["sha256"]
    assert manifest["near_deduplication"] is False


def test_cross_split_exact_duplicate_is_rejected(tmp_path, monkeypatch):
    tokenizer, train, val = (tmp_path / name for name in
                             ("tokenizer.json", "train.txt", "val.txt"))
    make_tokenizer(tokenizer)
    train.write_text("Alpha   beta", encoding="utf-8")
    val.write_text("alpha beta", encoding="utf-8")
    with pytest.raises(ValueError, match="Train/validation leakage"):
        run(monkeypatch, ["--train-input", train, "--val-input", val,
                          "--tokenizer", tokenizer, "--output-dir", tmp_path / "out"])


def test_legacy_random_split_remains_supported(tmp_path, monkeypatch):
    tokenizer, source = tmp_path / "tokenizer.json", tmp_path / "corpus.txt"
    make_tokenizer(tokenizer)
    source.write_text("alpha beta\n\ngamma delta\n\nepsilon zeta", encoding="utf-8")
    output = tmp_path / "out"
    run(monkeypatch, ["--input", source, "--tokenizer", tokenizer, "--output-dir", output,
                      "--val-ratio", "0.34", "--seed", "7"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_method"] == "seeded_document_split"
    assert manifest["partitions"]["train"]["documents"] == 2
    assert manifest["partitions"]["validation"]["documents"] == 1


def test_duplicates_inside_partition_are_removed(tmp_path, monkeypatch):
    tokenizer, train, val = (tmp_path / name for name in
                             ("tokenizer.json", "train.txt", "val.txt"))
    make_tokenizer(tokenizer)
    train.write_text("alpha beta\n\nALPHA   BETA\n\ngamma delta", encoding="utf-8")
    val.write_text("epsilon zeta", encoding="utf-8")
    output = tmp_path / "out"
    run(monkeypatch, ["--train-input", train, "--val-input", val,
                      "--tokenizer", tokenizer, "--output-dir", output])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["partitions"]["train"]["documents"] == 2
    assert manifest["partitions"]["train"]["duplicates_removed"] == 1
