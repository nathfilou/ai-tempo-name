"""Compare public lm-evaluation-harness reports using the actual evaluator schema."""
import argparse
import json
from pathlib import Path


PROTOCOL_FIELDS = (
    "benchmark_suite",
    "lm_eval_version",
    "tasks",
    "limit",
    "fewshot_override",
    "batch_size",
    "seed",
)


def load_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    required = (*PROTOCOL_FIELDS, "results", "backend", "artifacts")
    missing = [key for key in required if key not in report]
    if missing:
        raise ValueError(f"{path}: missing report fields {missing}")
    if not isinstance(report["results"], dict) or not isinstance(
        report["results"].get("results"), dict
    ):
        raise ValueError(f"{path}: results.results must contain task metrics")
    if not isinstance(report["artifacts"], dict):
        raise ValueError(f"{path}: artifacts must be an object")
    if report["backend"] == "filou" and not report["artifacts"].get("tokenizer_sha256"):
        raise ValueError(f"{path}: native FilouLM report is missing artifacts.tokenizer_sha256")
    return report


def validate_compatible_reports(reports):
    if len(reports) < 2:
        raise ValueError("at least two reports are required")
    for field in PROTOCOL_FIELDS:
        values = {json.dumps(report[field], sort_keys=True) for report in reports}
        if len(values) != 1:
            raise ValueError(f"Reports use different {field}; comparison refused.")

    # Only native FilouLM checkpoints share a tokenizer contract. HF baselines
    # necessarily use their own tokenizers, so they are not compared here.
    dtypes = {report["artifacts"].get("dtype") for report in reports}
    if None in dtypes or len(dtypes) != 1:
        raise ValueError("Reports use different or missing artifacts.dtype; comparison refused.")

    native = [report for report in reports if report["backend"] == "filou"]
    fingerprints = {report["artifacts"].get("tokenizer_sha256") for report in native}
    if len(native) > 1 and (None in fingerprints or len(fingerprints) != 1):
        raise ValueError(
            "Native FilouLM reports must have the same artifacts.tokenizer_sha256."
        )


def numeric_metrics(task_metrics):
    return {
        key: value
        for key, value in task_metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not key.endswith("_stderr")
    }


def compare_task_metrics(baseline, candidate):
    base_tasks = baseline["results"]["results"]
    candidate_tasks = candidate["results"]["results"]
    if set(base_tasks) != set(candidate_tasks):
        raise ValueError("Reports contain different evaluated tasks; comparison refused.")

    rows = []
    for task in sorted(base_tasks):
        base_metrics = numeric_metrics(base_tasks[task])
        candidate_metrics = numeric_metrics(candidate_tasks[task])
        if set(base_metrics) != set(candidate_metrics):
            raise ValueError(f"Reports contain different metrics for task {task!r}")
        common = sorted(base_metrics)
        if not common:
            raise ValueError(f"No numeric metrics for task {task!r}")
        for metric in common:
            before, after = float(base_metrics[metric]), float(candidate_metrics[metric])
            rows.append((task, metric, before, after, after - before))
    return rows


def report_name(report, fallback):
    artifacts = report.get("artifacts", {})
    return artifacts.get("model_id") or artifacts.get("checkpoint_sha256") or fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()
    baseline = load_report(args.baseline)
    reports = [(path, load_report(path)) for path in args.candidates]
    validate_compatible_reports([baseline, *(report for _, report in reports)])

    print(f"Baseline: {report_name(baseline, args.baseline)}")
    for path, candidate in reports:
        print(f"\nCandidate: {report_name(candidate, path)}")
        print("Task | Metric | Baseline | Candidate | Δ")
        print("---|---|---:|---:|---:")
        for task, metric, before, after, delta in compare_task_metrics(baseline, candidate):
            print(f"{task} | {metric} | {before:.4f} | {after:.4f} | {delta:+.4f}")


if __name__ == "__main__":
    main()
