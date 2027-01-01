import json

import pytest

from scripts.balance_corpus import allocate_quotas, main, parse_targets


def record(text, language, domain="general", quality=0.8):
    return {
        "text": text, "language": language, "domain": domain,
        "language_confidence_heuristic": quality,
        "word_count": 120,
        "quality": {"alpha_ratio": 0.95, "max_word_frequency_ratio": 0.02},
    }


def test_default_language_balancing_downsamples_majority(tmp_path, monkeypatch):
    rows = [record(f"fr document {i}", "fr") for i in range(8)]
    rows += [record(f"en document {i}", "en") for i in range(3)]
    source, output, report_path = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    rows.append(dict(rows[0]))  # exact duplicate must not inflate language counts
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "balance_corpus.py", "--input", str(source), "--output", str(output), "--report", str(report_path),
    ])
    main()
    selected = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(selected) == 6
    assert report["statistics"]["output_languages"] == {"en": 3, "fr": 3}
    assert report["statistics"]["documents_removed_by_selection"] == 5
    assert report["statistics"]["exact_duplicates_removed"] == 1


def test_custom_targets_and_domain_balancing(tmp_path, monkeypatch):
    rows = []
    for lang in ("fr", "en"):
        for domain in ("code", "science"):
            for i in range(20):
                rows.append(record(f"{lang} {domain} {i}", lang, domain))
    source, output, report_path = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "balance_corpus.py", "--input", str(source), "--output", str(output),
        "--language-target", "fr=0.6,en=0.4",
        "--balance-domains", "--domain-target", "code=0.5,science=0.5", "--max-docs", "40",
        "--report", str(report_path),
    ])
    main()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["selection"]["balance_domains"] is True
    assert sum(report["selection"]["stratum_quotas"].values()) == 40
    assert report["statistics"]["output_languages"] == {"en": 16, "fr": 24}


def test_quota_allocator_respects_capacities():
    quotas = allocate_quotas({"fr": [1, 2], "en": [3] * 10},
                             {"fr": 0.5, "en": 0.5}, 8)
    assert quotas == {"fr": 2, "en": 6}


def test_target_parser_rejects_missing_or_invalid_categories():
    with pytest.raises(ValueError, match="absent"):
        parse_targets("fr=0.5,de=0.5", ["fr", "en"], "language")
    with pytest.raises(ValueError, match="Invalid"):
        parse_targets("fr=0,en=1", ["fr", "en"], "language")


def test_quality_ranking_prefers_substantive_non_repetitive_text(tmp_path, monkeypatch):
    weak = record("weak low quality text", "fr", quality=0.1)
    weak["quality"] = {"alpha_ratio": 0.7, "max_word_frequency_ratio": 0.8}
    strong = record("strong high quality text", "fr", quality=0.9)
    strong["quality"] = {"alpha_ratio": 1.0, "max_word_frequency_ratio": 0.01}
    rows = [weak, strong, dict(weak, text="another weak document"),
            dict(strong, text="another strong document")]
    source, output, report_path = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "balance_corpus.py", "--input", str(source), "--output", str(output),
        "--report", str(report_path), "--max-docs", "2",
    ])
    main()
    selected = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(selected) == 2
    assert all(row["quality"]["alpha_ratio"] == 1.0 for row in selected)


def test_domain_balancing_rejects_empty_language_domain_strata(tmp_path, monkeypatch):
    rows = [record(f"fr code {i}", "fr", "code") for i in range(5)]
    rows += [record(f"en science {i}", "en", "science") for i in range(5)]
    source, output, report_path = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "balance_corpus.py", "--input", str(source), "--output", str(output),
        "--report", str(report_path), "--balance-domains",
    ])
    with pytest.raises(ValueError, match="empty strata"):
        main()
