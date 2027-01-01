"""Compare the linguistic quality proxy with independent human ratings."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def load_ratings(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{path}:{line_no}: expected an object with string 'text'")
            human = row.get("human_quality")
            # A merged review file contains the full corpus; only a subset is rated.
            # Unrated rows are intentionally excluded from calibration statistics.
            if human is None:
                continue
            quality = row.get("quality")
            proxy = quality.get("semantic_quality_proxy") if isinstance(quality, dict) else None
            if proxy is None:
                raise ValueError(
                    f"{path}:{line_no}: rated rows require "
                    "quality.semantic_quality_proxy"
                )
            try:
                human, proxy = float(human), float(proxy)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: scores must be numeric") from exc
            if not math.isfinite(human) or not 1 <= human <= 5:
                raise ValueError(f"{path}:{line_no}: human_quality must be between 1 and 5")
            if not math.isfinite(proxy) or not 0 <= proxy <= 1:
                raise ValueError(
                    f"{path}:{line_no}: semantic_quality_proxy must be between 0 and 1"
                )
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            identity = row.get("review_id") or text_hash[:16]
            if identity != text_hash[:16]:
                raise ValueError(f"{path}:{line_no}: review_id does not match text")
            if identity in seen:
                raise ValueError(f"{path}:{line_no}: duplicate review_id/text")
            seen.add(identity)
            rows.append({
                "human": human,
                "proxy": proxy,
                "language": str(row.get("language", "unknown")).lower(),
                "domain": str(row.get("domain", "unknown")).lower(),
            })
    if len(rows) < 2:
        raise ValueError("At least two independently rated documents are required")
    return rows


def pearson(xs, ys):
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    centered_x = [value - mean_x for value in xs]
    centered_y = [value - mean_y for value in ys]
    denominator = math.sqrt(
        sum(value * value for value in centered_x)
        * sum(value * value for value in centered_y)
    )
    if denominator == 0:
        return None
    return sum(x * y for x, y in zip(centered_x, centered_y)) / denominator


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def summarize(rows, positive_at=4, proxy_threshold=0.6):
    human = [row["human"] for row in rows]
    proxy = [row["proxy"] for row in rows]
    errors = [abs((score - 1) / 4 - prediction) for score, prediction in zip(human, proxy)]
    squared = [error * error for error in errors]
    human_positive = [score >= positive_at for score in human]
    predicted_positive = [score >= proxy_threshold for score in proxy]
    tp = sum(actual and predicted for actual, predicted in zip(human_positive, predicted_positive))
    fp = sum(not actual and predicted for actual, predicted in zip(human_positive, predicted_positive))
    fn = sum(actual and not predicted for actual, predicted in zip(human_positive, predicted_positive))
    tn = len(rows) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {
        "documents": len(rows),
        "human_mean_1_to_5": round(statistics.fmean(human), 4),
        "proxy_mean_0_to_1": round(statistics.fmean(proxy), 4),
        "mae_normalized": round(statistics.fmean(errors), 4),
        "rmse_normalized": round(math.sqrt(statistics.fmean(squared)), 4),
        "pearson": _rounded(pearson(human, proxy)),
        "spearman": _rounded(pearson(average_ranks(human), average_ranks(proxy))),
        "classification": {
            "human_positive_at": positive_at,
            "proxy_threshold": proxy_threshold,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": _rounded(precision),
            "recall": _rounded(recall),
            "f1": _rounded(f1),
        },
    }


def _rounded(value):
    return round(value, 4) if value is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Human-rated JSONL with machine scores")
    parser.add_argument("--output", default="quality_calibration_report.json")
    parser.add_argument("--positive-at", type=int, default=4,
                        help="Human rating >= this value counts as positive (1-5)")
    parser.add_argument("--proxy-threshold", type=float, default=0.6)
    args = parser.parse_args()
    if not 2 <= args.positive_at <= 5:
        parser.error("--positive-at must be between 2 and 5")
    if not math.isfinite(args.proxy_threshold) or not 0 <= args.proxy_threshold <= 1:
        parser.error("--proxy-threshold must be between 0 and 1")
    source, output = Path(args.input).resolve(), Path(args.output).resolve()
    if source == output:
        parser.error("input and output paths must be different")
    input_documents = sum(1 for line in source.open(encoding="utf-8") if line.strip())
    rows = load_ratings(source)
    languages, domains = defaultdict(list), defaultdict(list)
    for row in rows:
        languages[row["language"]].append(row)
        domains[row["domain"]].append(row)
    report = {
        "schema_version": 1,
        "method": "comparison against independent human ratings; proxy is not ground truth",
        "input": {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "documents": input_documents,
            "rated_documents": len(rows),
        },
        "overall": summarize(rows, args.positive_at, args.proxy_threshold),
        "by_language": {
            key: summarize(group, args.positive_at, args.proxy_threshold)
            for key, group in sorted(languages.items())
        },
        "by_domain": {
            key: summarize(group, args.positive_at, args.proxy_threshold)
            for key, group in sorted(domains.items())
        },
        "interpretation": {
            "sample_warning": (
                "Small sample: treat all metrics as exploratory; target at least 100 "
                "ratings overall and inspect each important language/domain."
                if len(rows) < 100 else
                "Review subgroup sizes and confidence intervals before making decisions."
            ),
            "limitations": [
                "Human ratings are subjective; use a written rubric and preferably two reviewers.",
                "Pearson/Spearman correlations do not prove semantic understanding or causality.",
                "Do not tune and report thresholds on the same small sample.",
                "This report does not automatically calibrate or change the production score.",
            ],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rated={len(rows)} pearson={report['overall']['pearson']} "
          f"spearman={report['overall']['spearman']}")
    print(f"report={output}")


if __name__ == "__main__":
    main()
