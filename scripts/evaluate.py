"""Evaluate a FilouLM checkpoint on a reproducible JSONL task suite.

This is a lightweight project benchmark, not an official leaderboard score.
"""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from filouai.evaluation import file_sha256, load_tasks, score_answer
from filouai.model import FilouLM, ModelConfig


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
