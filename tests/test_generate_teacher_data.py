import json
from types import SimpleNamespace

import pytest

from scripts.generate_teacher_data import generate_ollama_answer, read_prompts


def test_read_prompts_accepts_seed_metadata_and_deduplicates(tmp_path):
    source = tmp_path / "prompts.jsonl"
    source.write_text(
        json.dumps({"language": "fr", "prompt": "Bonjour"}) + "\n"
        + json.dumps({"language": "en", "prompt": "Bonjour"}) + "\n",
        encoding="utf-8",
    )
    prompts = read_prompts(source)
    assert prompts == [[{"role": "user", "content": "Bonjour"}]]


def test_ollama_backend_sends_chat_payload_and_returns_content(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "  Réponse du modèle  "}}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    answer = generate_ollama_answer(
        "http://127.0.0.1:11434/", "local-model",
        [{"role": "user", "content": "Salut"}],
        128, 0.4, 0.9, 17, 30,
    )
    assert answer == "Réponse du modèle"
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["payload"]["model"] == "local-model"
    assert captured["payload"]["options"]["seed"] == 17
    assert captured["payload"]["stream"] is False
    assert captured["timeout"] == 30


def test_ollama_backend_reports_connection_errors(monkeypatch):
    import urllib.error

    def fail_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
    with pytest.raises(RuntimeError, match="Cannot reach Ollama"):
        generate_ollama_answer(
            "http://127.0.0.1:11434", "local-model",
            [{"role": "user", "content": "Salut"}],
            128, 0.4, 0.9, 17, 30,
        )
