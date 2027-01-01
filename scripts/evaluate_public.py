"""Run public academic benchmarks through EleutherAI lm-evaluation-harness.

Examples:
  python scripts/evaluate_public.py --backend filou --checkpoint runs/tiny/final.pt
  python scripts/evaluate_public.py --backend hf --model MODEL_ID
"""
import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import torch

DEFAULT_TASKS = [
    "mmlu",
    "gsm8k",
    "ifeval",
    "arc_challenge",
    "hellaswag",
    "truthfulqa_mc2",
    "french_bench",
    "belebele_fra_Latn",
    "belebele_eng_Latn",
    "mgsm_direct_fr",
    "mgsm_direct_en",
    "hendrycks_math",
    "mmlu_pro",
    "bbh",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_revision(model, revision):
    """Require immutable Hub SHAs while allowing local model directories."""
    if Path(model).exists():
        return
    if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(
            "--model-revision must be an immutable 40-character Hub commit SHA "
            "when --model is a Hub model ID."
        )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("filou", "hf"), default="filou")
    parser.add_argument("--checkpoint", help="Native FilouLM checkpoint")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--model", help="Hugging Face model ID/path for --backend hf")
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Required immutable 40-character Hub commit for reproducible HF baselines",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--limit", type=float, default=None,
                        help="Development smoke test only; omit for full official splits")
    parser.add_argument("--fewshot", type=int, default=None,
                        help="Override task few-shot count; preserves official task configs by default")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default="runs/public-benchmarks/results.json")
    parser.add_argument("--allow-unsafe-code", action="store_true",
                        help="Explicitly confirm unsafe code-execution tasks (e.g. HumanEval).")
    return parser


def main():
    args = build_parser().parse_args()
    if args.limit is not None and (
        args.limit <= 0 or (args.limit > 1 and not args.limit.is_integer())
    ):
        raise SystemExit(
            "--limit must be a positive integer or a fraction in (0, 1]; "
            "omit for full splits"
        )
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.backend == "filou" and not args.checkpoint:
        raise SystemExit("--checkpoint is required for --backend filou")
    if args.backend == "hf" and not args.model:
        raise SystemExit("--model is required for --backend hf")
    if args.backend == "hf":
        try:
            validate_model_revision(args.model, args.model_revision)
        except ValueError as exc:
            raise SystemExit(f"{exc} See configs/benchmark_baselines.json.") from exc
    if any("humaneval" in task.lower() or "mbpp" in task.lower() for task in args.tasks):
        if not args.allow_unsafe_code:
            raise SystemExit(
                "Code-execution benchmarks require --allow-unsafe-code and an isolated sandbox. "
                "Do not run generated code on your normal machine."
            )

    try:
        import lm_eval
        from lm_eval import simple_evaluate
    except ImportError as exc:
        raise SystemExit(
            'Missing public-evaluation dependencies. Install with: pip install -e ".[public-eval]"'
        ) from exc

    if args.backend == "filou":
        from filouai.lm_eval_adapter import FilouLMEval
        model = FilouLMEval(
            checkpoint=args.checkpoint,
            tokenizer=args.tokenizer,
            device=args.device,
            dtype=args.dtype,
        )
        model_artifacts = {
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "tokenizer_sha256": sha256_file(args.tokenizer),
            "parameters": model.model.parameter_count(),
            "context_length": model.max_length,
            "dtype": {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}[model.dtype_name],
        }
    else:
        from lm_eval.models.huggingface import HFLM
        hf_dtype = {
            "fp32": "float32",
            "fp16": "float16",
            "bf16": "bfloat16",
            "auto": "auto",
        }[args.dtype]
        model = HFLM(
            pretrained=args.model,
            revision=args.model_revision,
            device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
            dtype=hf_dtype,
            trust_remote_code=False,
            batch_size=args.batch_size,
        )
        model_artifacts = {
            "model_id": args.model,
            "revision": args.model_revision,
            "dtype": hf_dtype,
        }

    results = simple_evaluate(
        model=model,
        tasks=args.tasks,
        num_fewshot=args.fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        log_samples=True,
        bootstrap_iters=1000,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
        confirm_run_unsafe_code=args.allow_unsafe_code,
    )
    if results is None:
        raise RuntimeError("Evaluation returned no results")

    report = {
        "benchmark_suite": "EleutherAI/lm-evaluation-harness",
        "lm_eval_version": version("lm_eval"),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(model._device) if args.backend == "filou" else (
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        ),
        "backend": args.backend,
        "artifacts": model_artifacts,
        "tasks": args.tasks,
        "limit": args.limit,
        "fewshot_override": args.fewshot,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "unsafe_code_confirmed": args.allow_unsafe_code,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Saved public benchmark report: {output}")
    task_results = results.get("results", {})
    for task_name, metrics in sorted(task_results.items()):
        visible = ", ".join(
            f"{key}={value:.4f}" for key, value in metrics.items()
            if isinstance(value, (int, float)) and not key.endswith("_stderr")
        )
        print(f"{task_name}: {visible}")


if __name__ == "__main__":
    main()
