import pytest

from scripts.compare_evaluations import validate_compatible_reports


def report(benchmark="abc", generation=None):
    return {
        "benchmark_sha256": benchmark,
        "generation": generation or {
            "max_new_tokens": 64, "temperature": 0.0, "top_k": 0, "seed": 1234,
        },
    }


def test_comparison_accepts_identical_protocols():
    validate_compatible_reports([report(), report()])


def test_comparison_rejects_different_benchmarks():
    with pytest.raises(ValueError, match="different benchmark"):
        validate_compatible_reports([report(), report(benchmark="different")])


def test_comparison_rejects_different_generation_settings():
    other = report(generation={"max_new_tokens": 32, "temperature": 0.0})
    with pytest.raises(ValueError, match="generation settings"):
        validate_compatible_reports([report(), other])


def test_comparison_requires_two_reports():
    with pytest.raises(ValueError, match="at least two"):
        validate_compatible_reports([report()])
