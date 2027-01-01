"""Merge blinded human review ratings back into the original scored JSONL corpus."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def review_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_jsonl(path):
    rows = []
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
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-input", required=True)
    parser.add_argument("--ratings-input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aggregate", choices=("mean", "median"), default="mean")
    args = parser.parse_args()
    source = Path(args.scored_input).resolve()
    ratings_path = Path(args.ratings_input).resolve()
    output = Path(args.output).resolve()
    if len({source, ratings_path, output}) != 3:
        parser.error("scored input, ratings input and output paths must be different")
    scored = read_jsonl(source)
    ratings = read_jsonl(ratings_path)
    if not scored or not ratings:
        raise ValueError("Both scored corpus and human ratings must be non-empty")

    scored_by_id = {}
    for row in scored:
        if not row["text"].strip():
            raise ValueError("Scored corpus contains empty text")
        key = review_id(row["text"])
        if key in scored_by_id:
            raise ValueError("Scored corpus contains duplicate review texts")
        scored_by_id[key] = row

    grouped = defaultdict(list)
    for index, row in enumerate(ratings, 1):
        human = row.get("human_quality")
        if human is None:
            raise ValueError(f"ratings row {index}: human_quality is missing")
        try:
            human = float(human)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ratings row {index}: human_quality must be numeric") from exc
        if not math.isfinite(human) or not 1 <= human <= 5:
            raise ValueError(f"ratings row {index}: human_quality must be between 1 and 5")
        key = row.get("review_id") or review_id(row["text"])
        if key != review_id(row["text"]):
            raise ValueError(f"ratings row {index}: review_id does not match text")
        if key not in scored_by_id:
            raise ValueError(f"ratings row {index}: reviewed text not found in scored corpus")
        grouped[key].append(human)

    for key, values in grouped.items():
        score = statistics.fmean(values) if args.aggregate == "mean" else statistics.median(values)
        scored_by_id[key]["human_quality"] = round(score, 4)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"rated_documents={len(grouped)} reviewers={len(ratings)} output={output}")


if __name__ == "__main__":
    main()
