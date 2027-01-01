import json

from scripts.stream_hf_corpora import alpaca_messages, extract_messages, extract_text


def test_extracts_plain_pretraining_text():
    assert extract_text({"text": "A" * 140}) == "A" * 140
    assert extract_text({"text": "short"}) == ""


def test_extracts_only_valid_assistant_conversations():
    good = {"messages": [
        {"role": "user", "content": "Bonjour"},
        {"role": "assistant", "content": "Salut"},
    ]}
    assert extract_messages(good) == good["messages"]
    assert extract_messages({"messages": [{"role": "user", "content": "Bonjour"}]}) is None


def test_converts_alpaca_to_sft_messages():
    messages = alpaca_messages({
        "instruction": "Explique la gravité",
        "input": "En deux phrases",
        "output": "La gravité attire les objets.",
    })
    assert messages == [
        {"role": "user", "content": "Explique la gravité\nEn deux phrases"},
        {"role": "assistant", "content": "La gravité attire les objets."},
    ]
