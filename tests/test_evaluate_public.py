import pytest

from scripts.evaluate_public import validate_model_revision


def test_hub_model_requires_full_immutable_commit_sha():
    valid = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
    validate_model_revision("Qwen/Qwen3-0.6B-Base", valid)


@pytest.mark.parametrize("revision", [None, "main", "da87bfb", "g" * 40])
def test_hub_model_rejects_mutable_or_invalid_revision(revision):
    with pytest.raises(ValueError, match="40-character Hub commit SHA"):
        validate_model_revision("Qwen/Qwen3-0.6B-Base", revision)


def test_local_model_directory_does_not_need_hub_revision(tmp_path):
    validate_model_revision(str(tmp_path), None)
