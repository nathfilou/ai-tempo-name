"""Evaluate a FilouLM checkpoint on a reproducible JSONL task suite.

This is a lightweight project benchmark, not an official leaderboard score.
"""
import argparse
import hashlib
import json
import math
import random
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from filouai.model import FilouLM, ModelConfig


VALID_METRICS = {"exact_match", "contains", "token_f1"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(text.strip().split())


def token_f1(prediction, reference):
    predicted = normalize(prediction).split()
    expected = normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision = common / len(predicted)
    recall = common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction, references, metric):
    normalized_prediction = normalize(prediction)
    candidates = [normalize(item) for item in references]
    if metric == "exact_match":
        return float(normalized_prediction in candidates)
    if metric == "contains":
        return float(any(item and item in normalized_prediction for item in candidates))
    return max(token_f1(normalized_prediction, item) for item in candidates)


def load_tasks(path):
    tasks = []
    seen_ids = set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        required = {"id", "category", "prompt"}
        missing = required - task.keys()
        if missing:
            raise ValueError(f"{path}:{line_number}: missing fields {sorted(missing)}")
        task_id = str(task["id"])
        if task_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate task id {task_id!r}")
        seen_ids.add(task_id)
        references = task.get("answers", [task.get("reference", "")])
        if isinstance(references, str):
            references = [references]
        references = [str(value) for value in references if str(value)]
        metric = task.get("metric", "exact_match")
        if not references:
            raise ValueError(f"{path}:{line_number}: at least one reference answer is required")
        if metric not in VALID_METRICS:
            raise ValueError(f"{path}:{line_number}: unsupported metric {metric!r}")
        tasks.append({
            "id": task_id,
            "category": str(task["category"]),
            "prompt": str(task["prompt"]),
            "references": references,
            "metric": metric,
        })
    if not tasks:
        raise ValueError(f"No evaluation tasks found in {path}")
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--tasks", default="benchmarks/tasks.sample.jsonl")
    parser.add_argument("--out", default="runs/evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if args.top_k < 0:
        parser.error("--top-k must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ModelConfig(**state["config"])
    model = FilouLM(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    tasks = load_tasks(args.tasks)
    benchmark_sha256 = file_sha256(args.tasks)
    checkpoint_sha256 = file_sha256(args.checkpoint)
    tokenizer_sha256 = file_sha256(args.tokenizer)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = []
    category_scores = defaultdict(list)
    metric_scores = defaultdict(list)
    exact_matches = []
    generated_token_count = 0
    prompt_token_count = 0
    started = time.perf_counter()

    with torch.inference_mode():
        for task in tasks:
            encoded = tokenizer.encode(task["prompt"]).ids
            if not encoded:
                raise ValueError(f"Task {task['id']!r} produced an empty tokenized prompt")
            encoded = encoded[-config.max_seq_len:]
            prompt_token_count += len(encoded)
            input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            generated_ids = output_ids[0, len(encoded):].tolist()
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True)
            generated_token_count += len(generated_ids)
            score = score_answer(prediction, task["references"], task["metric"])
            exact = score_answer(prediction, task["references"], "exact_match")
            category_scores[task["category"]].append(score)
            metric_scores[task["metric"]].append(score)
            exact_matches.append(exact)
            results.append({
                "id": task["id"],
                "category": task["category"],
                "metric": task["metric"],
                "score": score,
                "exact_match": bool(exact),
                "prompt": task["prompt"],
                "references": task["references"],
                "prediction": prediction,
            })

    elapsed = time.perf_counter() - started
    overall = sum(item["score"] for item in results) / len(results)
    report = {
        "benchmark": "filouai-project-suite",
        "benchmark_version": 1,
        "warning": "Custom diagnostic suite; not directly comparable to official public leaderboard scores.",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": tokenizer_sha256,
        "benchmark_sha256": benchmark_sha256,
        "device": str(device),
        "runtime": {
            "python": __import__("platform").python_version(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "model": {
            "parameters": model.parameter_count(),
            "config": state["config"],
        },
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
        },
        "summary": {
            "tasks": len(results),
            "score": overall,
            "score_percent": 100 * overall,
            "exact_match_rate": sum(exact_matches) / len(exact_matches),
            "elapsed_seconds": elapsed,
            "prompt_tokens": prompt_token_count,
            "prompt_tokens_per_second": prompt_token_count / max(elapsed, 1e-9),
            "generated_tokens": generated_token_count,
            "generated_tokens_per_second": generated_token_count / max(elapsed, 1e-9),
            "peak_vram_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
            "peak_vram_reserved_bytes": (
                torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
            ),
        },
        "by_category": {
            name: {"tasks": len(values), "score": sum(values) / len(values)}
            for name, values in sorted(category_scores.items())
        },
        "by_metric": {
            name: {"tasks": len(values), "score": sum(values) / len(values)}
            for name, values in sorted(metric_scores.items())
        },
        "results": results,
    }

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"score={overall * 100:.2f}% exact_match={report['summary']['exact_match_rate'] * 100:.2f}%")
    print(f"tasks={len(tasks)} time={elapsed:.2f}s tokens/s={report['summary']['generated_tokens_per_second']:.2f}")
    print(f"report={output_path}")


if __name__ == "__main__":
    main()
