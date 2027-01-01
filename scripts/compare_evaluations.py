"""Compare diagnostic reports and detect regressions against the first (baseline) report."""
import argparse
import json
import sys
from pathlib import Path


def load_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("benchmark_sha256", "generation", "summary")
    missing = [key for key in required if key not in report]
    if missing:
        raise ValueError(f"{path}: missing report fields {missing}")
    summary = report["summary"]
    for key in ("score", "score_percent", "exact_match_rate"):
        if key not in summary:
            raise ValueError(f"{path}: summary is missing {key!r}")
        value = summary[key]
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 100.0:
            raise ValueError(f"{path}: summary.{key} must be a number in [0, 100]")
    return report


def validate_compatible_reports(reports):
    if len(reports) < 2:
        raise ValueError("at least two reports are required")
    if len({report["benchmark_sha256"] for report in reports}) != 1:
        raise ValueError("Reports use different benchmark files; comparison refused.")
    settings = {json.dumps(report["generation"], sort_keys=True) for report in reports}
    if len(settings) != 1:
        raise ValueError("Reports use different generation settings; comparison refused.")

    # Native FilouLM checkpoints must use the exact same tokenizer. External HF
    # baselines are allowed to use their own tokenizer and are not mixed into this check.
    native = [report for report in reports if report.get("checkpoint")]
    tokenizer_hashes = {
        report.get("tokenizer_sha256") for report in native
    }
    if len(native) > 1 and (None in tokenizer_hashes or len(tokenizer_hashes) != 1):
        raise ValueError(
            "Native FilouLM reports must have the same non-empty tokenizer_sha256."
        )


def category_deltas(baseline, candidate):
    base = baseline.get("by_category", {})
    current = candidate.get("by_category", {})
    if set(base) != set(current):
        raise ValueError("Reports contain different category sets; comparison refused.")
    return {
        name: current[name]["score"] - base[name]["score"]
        for name in sorted(base)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports", nargs="+",
        help="Evaluation JSON files. The first report is the baseline; later reports are candidates.",
    )
    parser.add_argument(
        "--max-regression", type=float, default=None,
        help="Fail with exit code 1 if any candidate drops more than this many percentage points overall or in a category.",
    )
    args = parser.parse_args()
    if len(args.reports) < 2:
        parser.error("provide at least two evaluation reports")
    if args.max_regression is not None and args.max_regression < 0:
        parser.error("--max-regression must be non-negative")

    reports = [(path, load_report(path)) for path in args.reports]
    validate_compatible_reports([report for _, report in reports])
    baseline_path, baseline = reports[0]
    baseline_score = baseline["summary"]["score"]

    print(f"Baseline: {baseline.get('checkpoint') or baseline.get('model_id') or baseline_path}")
    print("Model | Score | Δ baseline | Exact match | Tokens/s | Time (s)")
    print("---|---:|---:|---:|---:|---:")
    failed = False
    for path, report in reports[1:]:
        summary = report["summary"]
        delta = summary["score"] - baseline_score
        name = report.get("checkpoint") or report.get("model_id") or path
        print(
            f"{name} | {summary['score_percent']:.2f}% | "
            f"{delta * 100:+.2f} pp | "
            f"{summary['exact_match_rate'] * 100:.2f}% | "
            f"{summary.get('generated_tokens_per_second', 0.0):.2f} | "
            f"{summary.get('elapsed_seconds', 0.0):.2f}"
        )
        try:
            deltas = category_deltas(baseline, report)
        except ValueError:
            raise
        for category, category_delta in deltas.items():
            print(f"  {category}: {category_delta * 100:+.2f} pp")
        if args.max_regression is not None:
            threshold = args.max_regression / 100.0
            if delta < -threshold or any(value < -threshold for value in deltas.values()):
                failed = True

    if failed:
        print(
            f"REGRESSION: at least one overall/category score dropped by more "
            f"than {args.max_regression:.2f} percentage points.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
