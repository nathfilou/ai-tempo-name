"""Audit and filter sequence-level teacher demonstrations before student training.

This is a structural/heuristic gate, not a fact checker. Accepted samples still
need human or independent-model review for factual correctness and safety.
"""
import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path


WORD_RE = re.compile(r"\w+", re.UNICODE)


def prompt_fingerprint(messages):
    prompt = [message for message in messages if message.get("role") != "assistant"]
    payload = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def repeated_ngram_ratio(text, n=3):
    words = WORD_RE.findall(text.casefold())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[index:index + n]) for index in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def inspect_record(record, min_answer_chars, max_repeat_ratio):
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        return "missing_messages"
    messages = record["messages"]
    if not messages or any(
        not isinstance(item, dict)
        or item.get("role") not in {"system", "user", "assistant"}
        or not isinstance(item.get("content"), str)
        or not item["content"].strip()
        for item in messages
    ):
        return "invalid_message"
    if not any(item["role"] == "user" for item in messages):
        return "missing_user"
    assistant_messages = [item for item in messages if item["role"] == "assistant"]
    if not assistant_messages or messages[-1]["role"] != "assistant":
        return "missing_final_answer"
    answer = assistant_messages[-1]["content"].strip()
    if len(answer) < min_answer_chars:
        return "answer_too_short"
    if repeated_ngram_ratio(answer) > max_repeat_ratio:
        return "excessive_ngram_repetition"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw teacher JSONL")
    parser.add_argument("--accepted", default="data/distillation/teacher_candidates.jsonl")
    parser.add_argument("--rejected", default="data/distillation/teacher_rejected.jsonl")
    parser.add_argument("--report", default="data/distillation/filter_report.json")
    parser.add_argument("--min-answer-chars", type=int, default=80)
    parser.add_argument("--max-repeat-ratio", type=float, default=0.35)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.min_answer_chars < 1:
        parser.error("--min-answer-chars must be positive")
    if not 0 <= args.max_repeat_ratio <= 1:
        parser.error("--max-repeat-ratio must be between 0 and 1")

    source = Path(args.input)
    outputs = [Path(args.accepted), Path(args.rejected), Path(args.report)]
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.resolve() in {path.resolve() for path in outputs}:
        parser.error("Input and output paths must be different")
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("Accepted, rejected and report paths must be different")
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {', '.join(existing)}; pass --overwrite explicitly"
        )
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    seen_prompts = set()
    counts = Counter()
    accepted_count = 0
    rejected_count = 0
    with source.open(encoding="utf-8") as input_handle, outputs[0].open(
        "w", encoding="utf-8"
    ) as accepted_handle, outputs[1].open("w", encoding="utf-8") as rejected_handle:
        for line_number, line in enumerate(input_handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = None
                reason = "invalid_json"
            else:
                reason = inspect_record(
                    record, args.min_answer_chars, args.max_repeat_ratio
                )
            if reason is None:
                fingerprint = record.get("prompt_sha256")
                if not isinstance(fingerprint, str) or not fingerprint:
                    fingerprint = prompt_fingerprint(record["messages"])
                if fingerprint in seen_prompts:
                    reason = "duplicate_prompt"
                else:
                    seen_prompts.add(fingerprint)
            if reason is None:
                accepted_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                accepted_count += 1
                counts["accepted"] += 1
            else:
                rejected_handle.write(json.dumps(
                    {"line": line_number, "reason": reason, "record": record},
                    ensure_ascii=False,
                ) + "\n")
                rejected_count += 1
                counts[reason] += 1

    report = {
        "input": str(source),
        "accepted": accepted_count,
        "rejected": rejected_count,
        "min_answer_chars": args.min_answer_chars,
        "max_repeat_ngram_ratio": args.max_repeat_ratio,
        "rejection_reasons": dict(sorted(counts.items())),
        "limitations": [
            "Heuristics only: factual correctness, relevance, bias and safety require independent review.",
            "A teacher-generated answer is not guaranteed to be correct.",
        ],
    }
    outputs[2].write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
