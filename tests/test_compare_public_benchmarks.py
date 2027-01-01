import pytest

from scripts.compare_public_benchmarks import (
    compare_task_metrics,
    load_report,
    validate_compatible_reports,
)


def public_report(score=0.5, tasks=None, version="0.4.13", backend="hf"):
    artifacts = {
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "dtype": "bfloat16",
    }
    if backend == "filou":
        artifacts = {
            "checkpoint_sha256": "checkpoint-hash",
            "tokenizer_sha256": "same-tokenizer",
            "parameters": 100000000,
            "dtype": "bfloat16",
        }
    return {
        "benchmark_suite": "EleutherAI/lm-evaluation-harness",
        "lm_eval_version": version,
        "backend": backend,
        "artifacts": artifacts,
        "tasks": tasks or ["gsm8k", "mmlu"],
        "limit": None,
        "fewshot_override": None,
        "batch_size": 1,
        "seed": 1234,
        "results": {
            "results": {
                "gsm8k": {"exact_match,strict-match": score, "exact_match_stderr": 0.01},
                "mmlu": {"acc,none": score + 0.1},
            }
        },
    }


def test_public_comparison_extracts_metric_deltas():
    baseline = public_report(0.5)
    candidate = public_report(0.6)
    rows = compare_task_metrics(baseline, candidate)
    assert rows == [
        ("gsm8k", "exact_match,strict-match", 0.5, 0.6, pytest.approx(0.1)),
        ("mmlu", "acc,none", 0.6, 0.7, pytest.approx(0.1)),
    ]


def test_public_comparison_rejects_different_task_protocol():
    with pytest.raises(ValueError, match="different tasks"):
        validate_compatible_reports([
            public_report(),
            public_report(tasks=["gsm8k"]),
        ])


def test_public_comparison_rejects_different_harness_version():
    with pytest.raises(ValueError, match="lm_eval_version"):
        validate_compatible_reports([
            public_report(),
            public_report(version="0.5.0"),
        ])


def test_public_comparison_requires_same_task_results():
    baseline = public_report()
    candidate = public_report()
    candidate["results"]["results"].pop("mmlu")
    with pytest.raises(ValueError, match="different evaluated tasks"):
        compare_task_metrics(baseline, candidate)


def test_actual_native_reports_require_same_tokenizer_fingerprint():
    baseline = public_report(backend="filou")
    candidate = public_report(backend="filou")
    candidate["artifacts"]["tokenizer_sha256"] = "different-tokenizer"
    with pytest.raises(ValueError, match="artifacts.tokenizer_sha256"):
        validate_compatible_reports([baseline, candidate])


def test_hf_and_native_reports_can_use_different_tokenizers():
    validate_compatible_reports([
        public_report(backend="filou"),
        public_report(backend="hf"),
    ])


def test_load_report_requires_actual_evaluator_schema(tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"benchmark_suite": "test"}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing report fields"):
        load_report(path)



def test_comparison_rejects_dtype_mismatch():
    baseline = public_report()
    candidate = public_report()
    candidate["artifacts"]["dtype"] = "bfloat16"
    baseline["artifacts"]["dtype"] = "float16"
    with pytest.raises(ValueError, match="dtype"):
        validate_compatible_reports([baseline, candidate])


def test_comparison_requires_same_metric_keys_per_task():
    baseline = public_report()
    candidate = public_report()
    candidate["results"]["results"]["gsm8k"] = {"exact_match": 0.6}
    with pytest.raises(ValueError, match="different metrics"):
        compare_task_metrics(baseline, candidate)
