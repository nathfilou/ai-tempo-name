"""Compare public lm-evaluation-harness reports with matching protocols."""
import argparse
import json
from pathlib import Path


PROTOCOL_FIELDS = (
    "benchmark_suite",
    "lm_eval_version",
    "tasks",
    "limit",
    "fewshot_override",
    "seed",
)


def load_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in (*PROTOCOL_FIELDS, "results") if key not in report]
    if missing:
        raise ValueError(f"{path}: missing report fields {missing}")
    if not isinstance(report["results"], dict) or not isinstance(
        report["results"].get("results"), dict
    ):
        raise ValueError(f"{path}: results.results must contain task metrics")
    return report


def validate_compatible_reports(reports):
    if len(reports) < 2:
        raise ValueError("at least two reports are required")
    for field in PROTOCOL_FIELDS:
        values = {json.dumps(report[field], sort_keys=True) for report in reports}
        if len(values) != 1:
            raise ValueError(f"Reports use different {field}; comparison refused.")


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
        common = sorted(set(base_metrics) & set(candidate_metrics))
        if not common:
            raise ValueError(f"No common numeric metrics for task {task!r}")
        for metric in common:
            before, after = float(base_metrics[metric]), float(candidate_metrics[metric])
            rows.append((task, metric, before, after, after - before))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()
    baseline = load_report(args.baseline)
    reports = [(path, load_report(path)) for path in args.candidates]
    validate_compatible_reports([baseline, *(report for _, report in reports)])

    baseline_name = baseline.get("artifacts", {}).get("model_id") or baseline.get(
        "artifacts", {}
    ).get("checkpoint") or args.baseline
    print(f"Baseline: {baseline_name}")
    for path, candidate in reports:
        candidate_name = candidate.get("artifacts", {}).get("model_id") or candidate.get(
            "artifacts", {}
        ).get("checkpoint") or path
        print(f"\nCandidate: {candidate_name}")
        print("Task | Metric | Baseline | Candidate | Δ")
        print("---|---|---:|---:|---:")
        for task, metric, before, after, delta in compare_task_metrics(baseline, candidate):
            print(f"{task} | {metric} | {before:.4f} | {after:.4f} | {delta:+.4f}")


if __name__ == "__main__":
    main()
