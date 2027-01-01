"""Run the same diagnostic JSONL suite against a Hugging Face causal LM.

Install optional dependencies with: pip install -e ".[eval]"
"""
import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from filouai.evaluation import load_tasks, score_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local directory")
    parser.add_argument("--tasks", default="benchmarks/tasks.sample.jsonl")
    parser.add_argument("--out", default="runs/hf-evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.max_new_tokens < 0 or args.temperature < 0 or not math.isfinite(args.temperature):
        parser.error("invalid generation limits")
    if args.top_k < 0:
        parser.error("--top-k must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tasks = load_tasks(args.tasks)
    benchmark_hash = hashlib.sha256(Path(args.tasks).read_bytes()).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", trust_remote_code=False
    )
    model.eval()
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    input_device = model.get_input_embeddings().weight.device
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if not isinstance(context_limit, int) or context_limit <= 0:
        context_limit = 4096

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results = []
    category_scores = defaultdict(list)
    metric_scores = defaultdict(list)
    exact_matches = []
    generated_tokens = 0
    started = time.perf_counter()

    with torch.inference_mode():
        for task in tasks:
            encoded = tokenizer(
                task["prompt"], return_tensors="pt", truncation=True,
                max_length=context_limit,
            )
            input_ids = encoded["input_ids"].to(input_device)
            attention_mask = encoded["attention_mask"].to(input_device)
            prompt_len = input_ids.shape[1]
            kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "pad_token_id": tokenizer.pad_token_id,
                "attention_mask": attention_mask,
            }
            if args.temperature > 0:
                kwargs["temperature"] = args.temperature
                if args.top_k > 0:
                    kwargs["top_k"] = args.top_k
            output_ids = model.generate(input_ids, **kwargs)
            generated_ids = output_ids[0, prompt_len:].tolist()
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True)
            generated_tokens += len(generated_ids)
            score = score_answer(prediction, task["references"], task["metric"])
            exact = score_answer(prediction, task["references"], "exact_match")
            category_scores[task["category"]].append(score)
            metric_scores[task["metric"]].append(score)
            exact_matches.append(exact)
            results.append({
                "id": task["id"], "category": task["category"],
                "metric": task["metric"], "score": score,
                "exact_match": bool(exact), "prompt": task["prompt"],
                "references": task["references"], "prediction": prediction,
            })

    elapsed = time.perf_counter() - started
    report = {
        "benchmark": "filouai-project-suite",
        "benchmark_version": 1,
        "warning": "Custom diagnostic suite; not an official leaderboard score.",
        "model_id": args.model,
        "benchmark_sha256": benchmark_hash,
        "device": str(input_device),
        "model": {"parameters": sum(p.numel() for p in model.parameters())},
        "generation": {
            "max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
            "top_k": args.top_k, "seed": args.seed,
        },
        "summary": {
            "tasks": len(results),
            "score": sum(item["score"] for item in results) / len(results),
            "score_percent": 100 * sum(item["score"] for item in results) / len(results),
            "exact_match_rate": sum(exact_matches) / len(exact_matches),
            "elapsed_seconds": elapsed,
            "generated_tokens": generated_tokens,
            "generated_tokens_per_second": generated_tokens / max(elapsed, 1e-9),
            "peak_vram_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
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
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"score={report['summary']['score_percent']:.2f}%")
    print(f"tasks={len(tasks)} time={elapsed:.2f}s tokens/s={report['summary']['generated_tokens_per_second']:.2f}")
    print(f"report={output}")


if __name__ == "__main__":
    main()
