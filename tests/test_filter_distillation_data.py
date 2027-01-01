import json

from scripts.filter_distillation_data import (
    inspect_record,
    prompt_fingerprint,
    repeated_ngram_ratio,
)


def valid_record(answer=None):
    return {
        "messages": [
            {"role": "user", "content": "Explique la gravité."},
            {
                "role": "assistant",
                "content": answer or (
                    "La gravité est une interaction fondamentale qui attire les objets "
                    "ayant une masse les uns vers les autres. Elle explique notamment "
                    "la chute des objets et le mouvement des planètes."
                ),
            },
        ]
    }


def test_filter_accepts_well_formed_non_repetitive_answer():
    assert inspect_record(valid_record(), 80, 0.35) is None


def test_filter_rejects_short_answer():
    assert inspect_record(valid_record("Oui."), 80, 0.35) == "answer_too_short"


def test_filter_rejects_repeated_trigrams():
    answer = " ".join(["la même phrase revient toujours"] * 12)
    assert repeated_ngram_ratio(answer) > 0.35
    assert inspect_record(valid_record(answer), 80, 0.35) == "excessive_ngram_repetition"


def test_prompt_fingerprint_ignores_teacher_answer():
    first = valid_record("Réponse correcte suffisamment longue pour passer le contrôle.")
    second = valid_record("Une autre réponse suffisamment longue pour passer le contrôle.")
    assert prompt_fingerprint(first["messages"]) == prompt_fingerprint(second["messages"])


def test_cli_outputs_accepted_rejected_and_report(tmp_path):
    source = tmp_path / "teacher.jsonl"
    accepted = tmp_path / "accepted.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    report = tmp_path / "report.json"
    records = [valid_record(), valid_record("Non.")]
    source.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\\n" for item in records),
        encoding="utf-8",
    )
    from scripts.filter_distillation_data import main
    import sys

    old_argv = sys.argv
    try:
        sys.argv = [
            "filter_distillation_data.py", "--input", str(source),
            "--accepted", str(accepted), "--rejected", str(rejected),
            "--report", str(report), "--min-answer-chars", "80",
        ]
        main()
    finally:
        sys.argv = old_argv
    assert len(accepted.read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads(rejected.read_text(encoding="utf-8"))["reason"] == "answer_too_short"
    assert json.loads(report.read_text(encoding="utf-8"))["accepted"] == 1
