import json

import pytest

from scripts.score_corpus_quality import main, score_document


def test_coherent_french_text_gets_linguistic_features():
    text = (
        "Le modèle apprend avec des données variées. Cependant, il doit vérifier "
        "chaque réponse parce que les erreurs peuvent se répéter. Ainsi, les tests "
        "permettent de mesurer les progrès. Enfin, cette méthode améliore le système."
    )
    result = score_document(text, "fr")
    assert 0 <= result["semantic_quality_proxy"] <= 1
    assert result["semantic_quality_components"]["discourse_connectors"] > 0
    assert result["semantic_quality_stats"]["sentence_count"] == 4


def test_annotation_preserves_records_and_reports(tmp_path, monkeypatch):
    source = tmp_path / "in.jsonl"
    output = tmp_path / "out.jsonl"
    report = tmp_path / "report.json"
    rows = [
        {"text": "Le système apprend. Cependant, il vérifie les résultats. Ainsi, les tests sont utiles.", "language": "fr", "domain": "tech"},
        {"text": "The system learns. However, it checks results. Therefore, the tests are useful.", "language": "en", "domain": "tech"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "score_corpus_quality.py", "--input", str(source), "--output", str(output),
        "--report", str(report),
    ])
    main()
    scored = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    stats = json.loads(report.read_text(encoding="utf-8"))["statistics"]
    assert len(scored) == 2
    assert all("semantic_quality_proxy" in row["quality"] for row in scored)
    assert stats["languages"]["fr"]["documents"] == 1
    assert stats["domains"]["tech"]["documents"] == 2


def test_optional_threshold_filters_but_default_only_annotates(tmp_path, monkeypatch):
    source, output, report = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    rows = [
        {"text": "abc " * 50, "language": "en"},
        {"text": "The system learns from examples. However, it checks every result. Therefore, errors are detected. Finally, the process improves reliability.", "language": "en"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "score_corpus_quality.py", "--input", str(source), "--output", str(output),
        "--report", str(report), "--min-semantic-score", "0.5",
    ])
    main()
    scored = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(scored) == 1
    assert scored[0]["quality"]["semantic_quality_proxy"] >= 0.5


def test_invalid_threshold_rejected(tmp_path, monkeypatch):
    source = tmp_path / "in.jsonl"
    source.write_text(json.dumps({"text": "A valid text."}) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "score_corpus_quality.py", "--input", str(source), "--min-semantic-score", "2",
    ])
    with pytest.raises(SystemExit):
        main()


def test_repeated_phrase_pattern_is_flagged():
    repeated = "the model learns language from data " * 12
    result = score_document(repeated, "en")
    assert result["semantic_quality_components"]["repetition_penalty"] == 0.0
    assert "repeated_character_or_phrase_pattern" in result["semantic_quality_warnings"]
