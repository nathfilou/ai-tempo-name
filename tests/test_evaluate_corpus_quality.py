import json

import pytest

from scripts.evaluate_corpus_quality import average_ranks, main, pearson, summarize
from scripts.export_quality_review import main as export_main


def test_correlations_handle_perfect_inverse_and_constant_values():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson([1, 1], [2, 3]) is None
    assert average_ranks([3, 1, 1]) == [3.0, 1.5, 1.5]


def test_summary_metrics_and_classification():
    rows = [
        {"human": 5.0, "proxy": 0.9, "language": "fr", "domain": "tech"},
        {"human": 1.0, "proxy": 0.1, "language": "en", "domain": "general"},
        {"human": 4.0, "proxy": 0.8, "language": "fr", "domain": "tech"},
    ]
    report = summarize(rows)
    assert report["pearson"] == pytest.approx(0.9919, abs=1e-4)
    assert report["spearman"] == pytest.approx(1.0)
    assert report["mae_normalized"] == pytest.approx(0.0833, abs=1e-4)
    assert report["classification"]["f1"] == 1.0


def test_export_is_blinded_and_stratified(tmp_path, monkeypatch):
    source, output = tmp_path / "scored.jsonl", tmp_path / "review.jsonl"
    rows = [
        {"text": f"French text {i}", "language": "fr", "domain": "tech",
         "quality": {"semantic_quality_proxy": 0.9}}
        for i in range(5)
    ] + [
        {"text": f"English text {i}", "language": "en", "domain": "general",
         "quality": {"semantic_quality_proxy": 0.2}}
        for i in range(5)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "export_quality_review.py", "--input", str(source), "--output", str(output),
        "--samples", "4", "--seed", "42",
    ])
    export_main()
    reviewed = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(reviewed) == 4
    assert {row["language"] for row in reviewed} == {"fr", "en"}
    assert all(row["human_quality"] is None for row in reviewed)
    assert all("quality" not in row for row in reviewed)


def test_evaluator_writes_report_and_subgroups(tmp_path, monkeypatch):
    source, output = tmp_path / "rated.jsonl", tmp_path / "report.json"
    rows = [
        {"text": "a", "human_quality": 5,
         "quality": {"semantic_quality_proxy": 0.9}, "language": "fr", "domain": "tech"},
        {"text": "b", "human_quality": 1,
         "quality": {"semantic_quality_proxy": 0.1}, "language": "en", "domain": "general"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "evaluate_corpus_quality.py", "--input", str(source), "--output", str(output),
    ])
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["spearman"] == 1.0
    assert report["by_language"]["fr"]["documents"] == 1
    assert "Small sample" in report["interpretation"]["sample_warning"]


def test_evaluator_rejects_missing_scores_and_invalid_human_range(tmp_path, monkeypatch):
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({
        "text": "text", "human_quality": 6,
        "quality": {"semantic_quality_proxy": 0.5},
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["evaluate_corpus_quality.py", "--input", str(source)])
    with pytest.raises(ValueError, match="between 1 and 5"):
        main()



def test_evaluator_skips_unrated_rows_from_merged_corpus(tmp_path, monkeypatch):
    source, output = tmp_path / "merged.jsonl", tmp_path / "report.json"
    rows = [
        {"text": "rated one", "human_quality": 5,
         "quality": {"semantic_quality_proxy": 0.9}},
        {"text": "not yet rated", "human_quality": None,
         "quality": {"semantic_quality_proxy": 0.2}},
        {"text": "rated two", "human_quality": 1,
         "quality": {"semantic_quality_proxy": 0.1}},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "evaluate_corpus_quality.py", "--input", str(source), "--output", str(output),
    ])
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["documents"] == 2
    assert report["input"]["documents"] == 3
    assert report["input"]["rated_documents"] == 2


def test_evaluator_rejects_review_id_that_does_not_match_text(tmp_path, monkeypatch):
    source = tmp_path / "bad_review.jsonl"
    row = {
        "text": "some reviewed text", "review_id": "not-the-hash",
        "human_quality": 4, "quality": {"semantic_quality_proxy": 0.7},
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["evaluate_corpus_quality.py", "--input", str(source)])
    with pytest.raises(ValueError, match="review_id does not match"):
        main()
