import json

import pytest

from scripts.merge_quality_reviews import main


def test_merge_restores_human_scores_without_removing_machine_scores(tmp_path, monkeypatch):
    scored = tmp_path / "scored.jsonl"
    ratings = tmp_path / "ratings.jsonl"
    output = tmp_path / "rated.jsonl"
    original = {
        "text": "A useful example document.",
        "language": "en",
        "quality": {"semantic_quality_proxy": 0.8},
    }
    review = {
        "review_id": __import__("hashlib").sha256(
            original["text"].encode("utf-8")
        ).hexdigest()[:16],
        "text": original["text"],
        "human_quality": 4,
    }
    scored.write_text(json.dumps(original) + "\n", encoding="utf-8")
    ratings.write_text(json.dumps(review) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "merge_quality_reviews.py", "--scored-input", str(scored),
        "--ratings-input", str(ratings), "--output", str(output),
    ])
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["human_quality"] == 4
    assert result["quality"]["semantic_quality_proxy"] == 0.8


def test_merge_rejects_unknown_review_text(tmp_path, monkeypatch):
    scored, ratings = tmp_path / "scored.jsonl", tmp_path / "ratings.jsonl"
    scored.write_text(json.dumps({"text": "original"}) + "\n", encoding="utf-8")
    ratings.write_text(json.dumps({
        "text": "different", "human_quality": 3,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "merge_quality_reviews.py", "--scored-input", str(scored),
        "--ratings-input", str(ratings), "--output", str(tmp_path / "out.jsonl"),
    ])
    with pytest.raises(ValueError, match="not found"):
        main()
