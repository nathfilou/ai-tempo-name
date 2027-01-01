"""Export a blinded, reproducible sample for human corpus-quality review."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def load_rows(path):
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
            if not row["text"].strip():
                raise ValueError(f"{path}:{line_no}: empty text")
            rows.append(row)
    if not rows:
        raise ValueError("Input corpus is empty")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Curated or scored JSONL corpus")
    parser.add_argument("--output", required=True, help="Blinded JSONL for human annotation")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if source == output:
        parser.error("input and output paths must be different")
    rows = load_rows(source)
    groups = defaultdict(list)
    for row in rows:
        language = str(row.get("language", "unknown")).lower()
        domain = str(row.get("domain", "unknown")).lower()
        groups[(language, domain)].append(row)

    rng = random.Random(args.seed)
    for items in groups.values():
        rng.shuffle(items)
    keys = sorted(groups)
    selected = []
    # Round-robin across language/domain strata prevents large groups dominating.
    while len(selected) < min(args.samples, len(rows)):
        added = False
        for key in keys:
            if groups[key] and len(selected) < min(args.samples, len(rows)):
                selected.append(groups[key].pop())
                added = True
        if not added:
            break

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            text = row["text"]
            review_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            # Deliberately omit all machine-generated quality scores and warnings.
            reviewed = {
                "review_id": review_id,
                "text": text,
                "language": str(row.get("language", "unknown")).lower(),
                "domain": str(row.get("domain", "unknown")).lower(),
                "human_quality": None,
                "reviewer_notes": "",
            }
            handle.write(json.dumps(reviewed, ensure_ascii=False) + "\n")
    print(f"exported={len(selected)} strata={len(keys)} output={output}")


if __name__ == "__main__":
    main()
