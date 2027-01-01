# FilouAI (working name)

> Compact general-purpose language-model research project. The project name is temporary.

**Status:** first trainable architecture and Colab pipeline committed; no checkpoint has been trained or validated yet.

## Goal

Build a compact language model with strong quality per parameter and per unit of compute. French and English are priorities. Quality claims will require reproducible evaluations against public baselines.

## Current implementation

The first experimental model is a decoder-only Transformer with:
- Rotary positional embeddings (RoPE)
- Grouped-query attention (GQA)
- RMSNorm and SwiGLU
- PyTorch scaled-dot-product attention (SDPA)
- Optional tied token embeddings
- Autoregressive generation

The starter configuration is intentionally small for pipeline validation. It is **not** a capable assistant yet. Training from scratch requires a large, clean, licensed corpus; a tiny upload only verifies that the pipeline runs.

## Quick start

Python 3.11+:

```bash
pip install -e .
python scripts/train_tokenizer.py --files data/raw/corpus.txt --vocab-size 8192
python scripts/prepare_data.py --input data/raw/corpus.txt
python scripts/train.py --config configs/tiny.yaml --out runs/tiny
python scripts/generate.py --checkpoint runs/tiny/final.pt --prompt "Bonjour"
```

A ready-to-open **single-code-cell Colab notebook** is at [notebooks/01_train_filou_colab.ipynb](notebooks/01_train_filou_colab.ipynb). It streams bounded French/English samples from Hugging Face automatically, pins dataset revisions, separates continuous pretraining text from assistant conversations, curates and balances the text corpus, freezes the tokenizer in Google Drive, then runs pretraining followed by assistant-only SFT. Checkpoints and source manifests are saved to Drive and interrupted runs resume automatically. Set the Colab runtime to GPU before running it. The stream limits are configurable in the first part of the cell; it does not download full multi-terabyte datasets. Dataset licenses and source-level terms still require review before commercial use. See [DATASETS.md](DATASETS.md). Do not commit datasets or model weights to Git.

## Evaluation

Run the project's diagnostic suite against a trained FilouLM checkpoint:

```bash
python scripts/evaluate.py --checkpoint runs/tiny/final.pt
```

Evaluate a Hugging Face causal model on the same prompts (optional dependencies):

```bash
pip install -e ".[eval]"
python scripts/evaluate_transformers.py --model MODEL_ID --out runs/baseline.json
python scripts/compare_evaluations.py runs/evaluation.json runs/baseline.json

# Compare a new checkpoint against a baseline and fail on drops > 2 percentage points
python scripts/compare_evaluations.py runs/baseline.json runs/candidate.json --max-regression 2
```

For regression checks, pass the baseline report first. The comparison refuses different task files or decoding settings, checks tokenizer fingerprints when comparing native FilouLM checkpoints, and prints score changes by category. `--max-regression` returns a failing exit code when the overall score or any category drops beyond the chosen percentage-point threshold.

The included sample suite is a small internal diagnostic, **not an official leaderboard benchmark**. For public benchmarks (MMLU, GSM8K, IFEval, ARC-Challenge, HellaSwag, TruthfulQA, FrenchBench and French Belebele), install `pip install -e ".[public-eval]"` and read [docs/PUBLIC_BENCHMARKS.md](docs/PUBLIC_BENCHMARKS.md).

Compare public benchmark reports with `python scripts/compare_public_benchmarks.py baseline.json candidate.json`. This checks the actual evaluator report schema, task list, harness version, limit, few-shot setting, batch size, seed, dtype and native tokenizer fingerprints before displaying metric deltas.

Pinned compact references for base and instruction-tuned tracks are listed in [`configs/benchmark_baselines.json`](configs/benchmark_baselines.json). See [`docs/PUBLIC_BENCHMARKS.md`](docs/PUBLIC_BENCHMARKS.md) for the fair-comparison protocol and 8 GB GPU settings. Hub model runs require an immutable 40-character commit SHA via `--model-revision`; mutable `main` revisions are rejected.

Human calibration for the corpus-quality proxy is documented in [docs/QUALITY_CALIBRATION.md](docs/QUALITY_CALIBRATION.md). Export a blinded sample with `scripts/export_quality_review.py`, rate it independently, merge ratings with `scripts/merge_quality_reviews.py`, then evaluate agreement with `scripts/evaluate_corpus_quality.py`.

## Supervised fine-tuning

The repository includes assistant-only supervised fine-tuning (SFT) for conversation JSONL. It masks system, user and tool tokens from the loss, deduplicates conversations, splits by conversation, and samples training windows containing assistant targets.

See [docs/SFT.md](docs/SFT.md) for accepted data formats and the full workflow. After preparing a licensed, privacy-reviewed conversation dataset:

```bash
python scripts/prepare_sft_data.py --input data/raw/sft.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/sft
python scripts/train.py --config configs/sft.yaml --out runs/sft --init-from runs/pretrain/final.pt
```

Only resume from a checkpoint whose model configuration exactly matches the selected profile. For CPU, use `configs/sft_cpu.yaml` with a CPU-pretrained checkpoint; for the larger GPU model, use `configs/sft.yaml`. SFT improves instruction-following behavior; it does not replace large-scale pretraining or supply broad knowledge by itself.

For inference, `scripts/generate.py` supports nucleus sampling (`--top-p`), repetition control (`--repetition-penalty`), device selection (`--device auto|cpu|cuda`), mixed precision (`--precision auto|fp32|fp16|bf16`) and CPU thread selection (`--threads`). CPU inference also offers optional dynamic INT8 quantization (`--quantize-int8`) to reduce Linear-layer memory use; measure it against FP32 because speed and quality effects depend on the processor. Use `--chat` to format a prompt as a User/Assistant exchange with the same BOS and role prefix used by the SFT data pipeline. Example:

```bash
python scripts/generate.py --checkpoint runs/sft/final.pt --prompt "Explique les fractions simplement." --chat --device auto --precision auto --top-p 0.9 --repetition-penalty 1.08
```

## Controlled training protocol

Hardware-specific training profiles are available:
- CPU: `configs/pretrain_cpu.yaml` (same 512-dimension, 12-layer, 16,384-vocabulary, 1024-token model capacity as GPU; FP32, gradient checkpointing, MKL-DNN and configurable CPU threads).
- CUDA GPU: `configs/pretrain_gpu.yaml` (512 hidden dimensions, 12 layers, 16,384-token vocabulary, 1,024 context, about 43.8M parameters, gradient checkpointing and micro-batch 1).
- Select explicitly with `python scripts/train.py --config configs/pretrain_cpu.yaml` or `--config configs/pretrain_gpu.yaml`. The GPU profile fails clearly if CUDA is unavailable; `--device auto` remains available to override config selection.
- Batch extraction uses vectorized NumPy memmap gathers to reduce Python overhead. The two profiles share model code and tokenizer/data format, but have different resource budgets.
- Matching CPU fine-tuning profiles are available as `configs/sft_cpu.yaml` and `configs/distill_cpu.yaml`. CPU and GPU profiles now use the same core model dimensions, vocabulary and context length; CPU uses FP32 and gradient checkpointing; GPU uses BF16 when supported and FP16 otherwise.
- The CPU profile is designed for comparable model capacity and potential answer quality, not GPU-level speed. The 43.8M-parameter architecture is still far smaller than a 20B model; the goal is to build a strong compact student and prove gains through training and evaluation. Training on CPU will take substantially longer.

The first pretraining and distillation experiment configs are now separated:
- [configs/pretrain_pilot.yaml](configs/pretrain_pilot.yaml): short, controlled pretraining pilot (not a production training budget).
- [configs/distill.yaml](configs/distill.yaml): conservative response-distillation SFT schedule.
- [docs/TRAINING_PROTOCOL.md](docs/TRAINING_PROTOCOL.md): data admission, leakage prevention, training gates, ablations and required experiment records.

Do not start a long run until corpus provenance, training rights, source-level split and tokenizer are checked. `scripts/curate_corpus.py` filters candidate documents, heuristically labels French/English, removes exact and approximate near-duplicates, and writes deterministic per-document train/validation JSONL plus a report. `scripts/score_corpus_quality.py` can annotate the training partition with transparent French/English linguistic-quality proxies and warning flags (not true semantic understanding or fact checking). `scripts/balance_corpus.py` then uses that score as 30% of its ranking when present and downsamples the training partition to balance languages (optionally domains); validation stays untouched. `scripts/train_tokenizer.py` reads JSONL `text` fields; fit it on the balanced train file only. `scripts/prepare_data.py` then encodes explicit partitions, rejects exact normalized cross-split duplicates, and writes SHA-256 integrity manifests. Language detection and SimHash are approximate; none of these tools verifies licensing or replaces manual review. The pilot is a pipeline check, not evidence of assistant quality.

## Knowledge distillation

A first sequence-level distillation pipeline is included: a Hugging Face teacher generates demonstrations, which are reviewed and then used to train the compact student with assistant-only SFT masking. Teacher and student tokenizers do not need to match for this response-distillation stage.

See [docs/DISTILLATION.md](docs/DISTILLATION.md). Generate demonstrations with `scripts/generate_teacher_data.py`, run `scripts/filter_distillation_data.py` for structural and repetition checks, manually review accepted answers, prepare them with `scripts/prepare_sft_data.py`, then train the student from a compatible base checkpoint. The filter is not a fact checker; teacher generations are not guaranteed to be correct. An optional FilouLM-to-FilouLM token-level KL mode is also available with `--teacher-checkpoint`, `--kd-alpha`, and `--kd-temperature`. It requires an identical tokenizer fingerprint. The default `--kd-top-k 64` compresses teacher distributions to top-k tokens plus a tail bucket to reduce peak VRAM; `--kd-top-k 0` selects full-vocabulary KL. See [docs/DISTILLATION.md](docs/DISTILLATION.md) for both workflows.

## Research discipline

- Reproduce reference methods from primary papers and official code before claiming a Marlin-style implementation.
- Keep model quality, reasoning methods, and adaptive compute experiments separate.
- Record dataset provenance, license, preprocessing, configuration, seed, hardware, loss, throughput, and memory.
- Compare models with identical prompts, tokenization rules, evaluation sets, and hardware.
- No claims of matching larger models without evidence.

## Next milestones

1. Validate the training pipeline on a small licensed corpus.
2. Build a robust dataset registry and evaluation harness.
3. Establish a strong pretrained baseline before investing in large-scale pretraining from scratch.
4. Investigate distillation, recurrent reasoning, adaptive compute, and quantization as measurable experiments.

See [ROADMAP](docs/ROADMAP.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [DATASETS](docs/DATASETS.md), and [RESEARCH](docs/RESEARCH.md).

## License

No project license has been selected yet. All rights are reserved by default until one is added.
