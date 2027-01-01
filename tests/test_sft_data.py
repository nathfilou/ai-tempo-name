from types import SimpleNamespace

from scripts.prepare_sft_data import encode_conversation, load_conversations


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[ord(char) for char in text])


def test_sft_masks_prompt_and_supervises_only_assistant_response():
    tokenizer = TinyTokenizer()
    messages = [
        ("system", "Be concise."),
        ("user", "Say hello."),
        ("assistant", "Hello!"),
    ]
    tokens, labels = encode_conversation(messages, tokenizer, bos_id=1, eos_id=2)

    assert len(tokens) == len(labels)
    assert tokens[0] == 1
    assert labels[0] == -100
    assistant_header = tokenizer.encode("\nAssistant: ").ids
    assistant_body = tokenizer.encode("Hello!").ids
    body_start = len(tokens) - len(assistant_body) - 1
    assert labels[body_start - len(assistant_header):body_start] == [-100] * len(assistant_header)
    assert labels[body_start:body_start + len(assistant_body)] == assistant_body
    assert labels[-1] == 2


def test_sft_loader_deduplicates_conversations(tmp_path):
    source = tmp_path / "conversations.jsonl"
    source.write_text(
        '{"instruction":"Question","output":"Answer"}\n'
        '{"instruction":"Question","output":"Answer"}\n'
        '{"messages":[{"role":"user","content":"Autre question"},'
        '{"role":"assistant","content":"Autre réponse"}]}\n',
        encoding="utf-8",
    )
    conversations, duplicates = load_conversations([source])
    assert len(conversations) == 2
    assert duplicates == 1
