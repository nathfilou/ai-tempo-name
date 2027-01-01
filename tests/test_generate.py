from types import SimpleNamespace

import pytest

from scripts.generate import build_prompt_ids


class FakeTokenizer:
    def __init__(self, bos_id=1):
        self.bos_id = bos_id

    def token_to_id(self, token):
        return self.bos_id if token == "[BOS]" else None

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[ord(char) for char in text])


def test_chat_prompt_uses_bos_and_sft_role_prefix():
    ids = build_prompt_ids(FakeTokenizer(), "Salut", chat=True)
    assert ids == [1] + [ord(char) for char in "\nUser: Salut\nAssistant: "]


def test_plain_prompt_does_not_add_chat_prefix():
    assert build_prompt_ids(FakeTokenizer(), "Salut", chat=False) == [
        ord(char) for char in "Salut"
    ]


def test_chat_prompt_requires_bos_token():
    with pytest.raises(ValueError, match="BOS"):
        build_prompt_ids(FakeTokenizer(bos_id=None), "Salut", chat=True)
