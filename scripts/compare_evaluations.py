"""Compare reports only when they use identical benchmark and decoding settings."""
import argparse
import json
from pathlib import Path


def load_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("benchmark_sha256", "generation", "summary")
    missing = [key for key in required if key not in report]
    if missing:
        raise ValueError(f"{path}: missing report fields {missing}")
    return report


def validate_compatible_reports(reports):
    if len(reports) < 2:
        raise ValueError("at least two reports are required")
    if len({report["benchmark_sha256"] for report in reports}) != 1:
        raise ValueError("Reports use different benchmark files; comparison refused.")
    settings = {json.dumps(report["generation"], sort_keys=True) for report in reports}
    if len(settings) != 1:
        raise ValueError("Reports use different generation settings; comparison refused.")


def validate_compatible_reports(reports):
    if len(reports) < 2:
        raise ValueError("at least two reports are required")
    if len({report["benchmark_sha256"] for report in reports}) != 1:
        raise ValueError("Reports use different benchmark files; comparison refused.")
    settings = {json.dumps(report["generation"], sort_keys=True) for report in reports}
    if len(settings) != 1:
        raise ValueError("Reports use different generation settings; comparison refused.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args()
    if len(args.reports) < 2:
        parser.error("provide at least two evaluation reports")
    reports = [(path, load_report(path)) for path in args.reports]
    validate_compatible_reports([report for _, report in reports])

    print("Model | Score | Exact match | Tokens/s | Time (s)")
    print("---|---:|---:|---:|---:")
    for path, report in sorted(
        reports, key=lambda item: item[1]["summary"]["score"], reverse=True
    ):
        summary = report["summary"]
        name = report.get("model_id") or report.get("checkpoint") or path
        print(
            f"{name} | {summary['score_percent']:.2f}% | "
            f"{summary['exact_match_rate'] * 100:.2f}% | "
            f"{summary['generated_tokens_per_second']:.2f} | "
            f"{summary['elapsed_seconds']:.2f}"
        )


if __name__ == "__main__":
    main()
