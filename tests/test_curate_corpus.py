import json
from pathlib import Path

from scripts.curate_corpus import main, NearDuplicateIndex


def test_simhash_near_duplicate_detection():
    base = ("the model learns language from clean and diverse data while the system "
            "produces complete useful sentences for reliable training " * 20)
    changed = base.replace("system", "pipeline", 1)
    index = NearDuplicateIndex(threshold=3)
    assert index.add_or_match(base) is False
    assert index.add_or_match(changed) is True


def test_curator_filters_duplicates_and_writes_report(tmp_path, monkeypatch):
    good_fr = ("Le modèle apprend le langage avec des données propres et variées. "
               "Les documents français doivent contenir des phrases complètes et utiles. "
               "Cette méthode permet de vérifier la qualité du corpus avant entraînement. ") * 3
    good_en = ("The model learns language from clean and diverse data. "
               "Documents should contain complete useful sentences for reliable training. "
               "This process helps evaluate corpus quality before the training stage. ") * 3
    near_fr = good_fr.replace("données propres", "données correctes")
    source = tmp_path / "raw.jsonl"
    source.write_text("".join(json.dumps({"text": text, "domain": "reference"}, ensure_ascii=False) + "\n"
                              for text in [good_fr, good_fr, good_en, near_fr, "short"])
                      , encoding="utf-8")
    output, report_path = tmp_path / "corpus.jsonl", tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", [
        "curate_corpus.py", "--input", str(source), "--output", str(output),
        "--report", str(report_path), "--min-chars", "100", "--min-words", "15",
    ])
    main()
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert records
    assert {row["language"] for row in records} == {"fr", "en"}
    assert report["statistics"]["rejection_reasons"]["exact_duplicate"] == 1
    assert report["output"]["sha256"]
    assert report["statistics"]["domains"] == {"reference": len(records)}
    assert report["split"]["train"]["documents"] + report["split"]["validation"]["documents"] == len(records)
    assert Path(report["split"]["train"]["path"]).is_file()
    assert Path(report["split"]["validation"]["path"]).is_file()
    assert report["limitations"]


def test_unknown_language_is_excluded_by_default(tmp_path, monkeypatch):
    source = tmp_path / "raw.txt"
    source.write_text(("qzxv plmok nijb uhyg trfd cvbg yhnm " * 15), encoding="utf-8")
    output, report_path = tmp_path / "out.jsonl", tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", [
        "curate_corpus.py", "--input", str(source), "--output", str(output),
        "--report", str(report_path), "--min-chars", "20", "--min-words", "5",
    ])
    main()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["statistics"]["documents_kept"] == 0
    assert report["statistics"]["rejection_reasons"]["unknown_language"] == 1
