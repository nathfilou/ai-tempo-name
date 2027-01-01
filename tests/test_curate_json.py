import json

from scripts.curate_corpus import read_documents


def test_reads_alpaca_json_records(tmp_path):
    path = tmp_path / "alpaca.json"
    path.write_text(json.dumps([
        {"instruction": "Explique la gravité", "input": "Simplement",
         "output": "La gravité attire les objets."},
        {"instruction": "Bonjour", "input": "", "output": "Salut !"},
    ], ensure_ascii=False), encoding="utf-8")
    records = list(read_documents(path))
    assert len(records) == 2
    assert records[0][0].splitlines() == [
        "Instruction : Explique la gravité",
        "Contexte : Simplement",
        "Réponse : La gravité attire les objets.",
    ]
    assert records[1][1] == "unknown"


def test_reads_json_text_field(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({"data": [{"text": "Un texte de test."}]}),
                    encoding="utf-8")
    assert list(read_documents(path)) == [("Un texte de test.", "unknown")]
