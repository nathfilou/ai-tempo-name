import pytest

from scripts.compare_evaluations import category_deltas, validate_compatible_reports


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



def test_native_reports_require_matching_tokenizer_fingerprint():
    first = report()
    second = report()
    first.update(checkpoint="base.pt", tokenizer_sha256="aaa")
    second.update(checkpoint="candidate.pt", tokenizer_sha256="bbb")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        validate_compatible_reports([first, second])


def test_native_reports_reject_missing_tokenizer_fingerprint():
    first = report()
    second = report()
    first.update(checkpoint="base.pt", tokenizer_sha256="aaa")
    second.update(checkpoint="candidate.pt")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        validate_compatible_reports([first, second])


def test_category_deltas_report_candidate_minus_baseline():
    baseline = {"by_category": {"fr": {"score": 0.6}, "math": {"score": 0.5}}}
    candidate = {"by_category": {"fr": {"score": 0.7}, "math": {"score": 0.4}}}
    assert category_deltas(baseline, candidate) == pytest.approx({
        "fr": 0.1, "math": -0.1,
    })


def test_category_deltas_reject_different_category_sets():
    baseline = {"by_category": {"fr": {"score": 0.6}}}
    candidate = {"by_category": {"en": {"score": 0.7}}}
    with pytest.raises(ValueError, match="category sets"):
        category_deltas(baseline, candidate)
