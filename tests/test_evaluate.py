import json

import pytest

from filouai.evaluation import load_tasks, normalize, score_answer, token_f1


def test_normalize_unicode_case_and_whitespace():
    assert normalize("  BONJOUR   le monde\n") == "bonjour le monde"


def test_exact_match_accepts_any_reference():
    assert score_answer("Paris", ["Lyon", "PARIS"], "exact_match") == 1.0
    assert score_answer("Paris !", ["Paris"], "exact_match") == 0.0


def test_contains_metric():
    assert score_answer("Il n'y a pas de fumée.", ["pas de fumée"], "contains") == 1.0
    assert score_answer("Tokyo", ["Paris"], "contains") == 0.0


def test_token_f1_partial_overlap():
    assert token_f1("le chat noir", "chat noir") == pytest.approx(0.8)
    assert token_f1("chien", "chat") == 0.0


def test_load_tasks_supports_single_and_multiple_answers(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps({
            "id": "a", "category": "fr", "prompt": "Question ?",
            "reference": "Paris",
        }) + "\n" +
        json.dumps({
            "id": "b", "category": "en", "prompt": "Question?",
            "answers": ["London", "Londres"], "metric": "contains",
        }) + "\n",
        encoding="utf-8",
    )
    tasks = load_tasks(path)
    assert len(tasks) == 2
    assert tasks[0]["references"] == ["Paris"]
    assert tasks[1]["references"] == ["London", "Londres"]


def test_load_tasks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    row = {"id": "same", "category": "fr", "prompt": "Q", "reference": "A"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(path)


def test_load_tasks_rejects_unknown_metric(tmp_path):
    path = tmp_path / "metric.jsonl"
    row = {
        "id": "x", "category": "fr", "prompt": "Q",
        "reference": "A", "metric": "made_up",
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported metric"):
        load_tasks(path)


def test_load_tasks_rejects_non_object_json(tmp_path):
    path = tmp_path / "not-object.jsonl"
    path.write_text('["not", "an", "object"]', encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_tasks(path)


def test_load_tasks_rejects_empty_prompt(tmp_path):
    path = tmp_path / "empty-prompt.jsonl"
    row = {"id": "x", "category": "fr", "prompt": "  ", "reference": "A"}
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        load_tasks(path)


def test_load_tasks_rejects_invalid_answers_type(tmp_path):
    path = tmp_path / "bad-answers.jsonl"
    row = {"id": "x", "category": "fr", "prompt": "Q", "answers": 42}
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(TypeError, match="answers"):
        load_tasks(path)
