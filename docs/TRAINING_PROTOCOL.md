# FilouAI training and distillation protocol

This protocol defines the first controlled experiment. It does not claim the current architecture or recipe is competitive. No model is considered trained or validated until the acceptance gates pass.

## 1. Separate experiment tracks

| Track | Starting point | Objective |
|---|---|---|
| Base pretraining | Random initialization | Learn language modeling from licensed text |
| SFT | Validated base checkpoint | Learn instruction following and conversational format |
| Response distillation | Same validated student base | Transfer selected teacher behaviours through reviewed answers |
| Logit distillation | Same-tokenizer FilouLM teacher | Transfer next-token probability distributions |

Never compare base and instruct checkpoints as if they were the same task. Never combine unrelated benchmark scores into one headline number.

## 2. Dataset admission gate

Before using a corpus, add it to DATASETS.md and record:
- Original publisher, exact dataset revision and retrieval date.
- License and terms permitting model training; separately record redistribution rights.
- Languages, domains, document count and raw size.
- Privacy, personal-data, safety and copyright review.
- Filtering, normalization, deduplication and document-boundary rules.
- Train/validation/test assignment and checksums.

Reject sources with unclear rights, private conversations, credentials, personal data without a valid basis, benchmark test answers, or incompatible terms. A public URL is not proof that training is permitted.

## 3. Split and leakage prevention

1. Deduplicate exact and near-duplicate documents before splitting.
2. Split by source document (and source/author where applicable), never by arbitrary token windows.
3. Keep all versions of a document in one partition.
4. Fit the tokenizer on the training partition only. Do not fit BPE merges on validation or test text.
5. Freeze benchmark test sets; never use their prompts or answers for training, teacher prompts, filtering or hyperparameter selection.
6. Keep a development set for iteration and a separate final test set.

scripts/prepare_data.py now supports both a legacy seeded document split and externally prepared train/validation files. In explicit mode, exact duplicates are removed within each partition and any cross-partition duplicate is rejected. Matching uses NFKC normalization, whitespace collapsing and case-folding before SHA-256. This is exact normalized deduplication only: near-duplicate detection is not implemented.

Each run writes manifest.json beside train.bin and val.bin. It records input file hashes and sizes, tokenizer hash and vocabulary size, split method/seed, document and token counts, output hashes, storage dtype and deduplication method. Preserve it with the experiment. It is an integrity record, not proof of licensing or a full document-level audit trail.

For strict experiments, prepare source-level splits independently and pass them explicitly:

    python scripts/prepare_data.py --train-input data/curated/train.jsonl --val-input data/curated/validation.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/pretrain

JSONL requires one object per line with a non-empty "text" field. Plain text uses blank-line-separated documents. The old --input mode remains supported for quick pilots.

## 4. Tokenizer and corpus preparation

The initial architecture uses an 8,192-token vocabulary and 1,024-token context. Once a checkpoint exists, do not retrain or edit its tokenizer.

Fit the tokenizer on train-only files:

    python scripts/train_tokenizer.py --files data/curated/train/*.txt --vocab-size 8192 --output artifacts/tokenizer.json

For the initial pilot, prepare one curated document pool and let prepare_data.py split by document:

    python scripts/prepare_data.py --input data/curated/pilot_documents.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/pretrain

Inspect token counts, document lengths, language/domain balance, duplicate rate and decoded samples. Verify EOS separates documents and no token ID exceeds the model vocabulary. Keep the source-level split and source checksums with the experiment. This current pilot pipeline is not yet a full immutable dataset-manifest workflow.

## 5. Controlled pretraining pilot

Use configs/pretrain_pilot.yaml only for the first pipeline and data-quality pilot:
- 384 hidden dimension, 8 layers, 8 heads, 8,192 vocabulary, 1,024 context.
- Micro-batch 2 × gradient accumulation 16 = 32,768 tokens per optimizer update.
- 1,000 updates process at most about 32.8 million input tokens (actual next-token targets are one token fewer per sequence).
- Peak learning rate 3e-4, 50 warmup updates, cosine decay to 3e-5.
- BF16 when supported, otherwise the trainer falls back to FP32.

Run:

    python scripts/train.py --config configs/pretrain_pilot.yaml --out runs/pretrain-pilot

This is a smoke/pilot budget, not enough evidence to promise a capable assistant. Review loss curves, validation loss, throughput, peak VRAM, generated samples and failure cases. Stop if validation loss diverges, data quality is poor, or memorization appears.

The trainer's current validation estimate samples random windows. It is a useful diagnostic, not a fully corpus-weighted perplexity report. Final evaluation should use a deterministic fixed validation stream and token-weighted negative log-likelihood.

## 6. Pretraining acceptance gate

Before a longer run:
- Train/validation source documents are disjoint and duplicate-audited.
- Tokenizer was fitted only on training documents and is now frozen.
- Dataset rights/provenance and corpus statistics are recorded.
- Pilot train loss decreases without non-finite updates.
- Validation loss improves without sustained divergence.
- At least 100 fixed prompts are inspected across French and English.
- Save checkpoint and tokenizer hashes, exact config, seed, package versions, hardware, runtime, tokens processed, tokens/sec and peak VRAM.
- Run the same pinned public base benchmark protocol as the references; preserve raw reports.

Only after these gates pass should a longer run be sized from observed data quality, throughput, validation curve and available compute. Do not choose max_steps blindly.

## 7. SFT and response distillation

First create a clean, diverse human-written SFT set and establish a non-distilled SFT baseline. Then generate a separate teacher dataset from prompts absent from benchmark and final test sets.

Teacher data requirements:
- Pin teacher model ID and immutable revision, license and generation parameters.
- Store prompt hashes and teacher provenance.
- Review answers for factuality, relevance, French quality, safety, refusal behaviour, formatting and repetition.
- Remove malformed, low-quality, duplicated and unsupported answers.
- Split by prompt/conversation before tokenization; keep prompt variants together.
- Never treat teacher outputs as ground truth by default.

Use configs/distill.yaml for the first response-distillation experiment. It uses a conservative 2e-5 peak LR and 1,000 updates. It must be adjusted only through controlled experiments. Architecture and tokenizer must match the base checkpoint.

    python scripts/generate_teacher_data.py --prompts data/raw/distillation_prompts.jsonl --teacher YOUR_PINNED_TEACHER_ID --out data/distillation/teacher.jsonl --batch-size 1 --max-new-tokens 512

    python scripts/prepare_sft_data.py --input data/distillation/teacher-reviewed.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/distillation/encoded

    python scripts/train.py --config configs/distill.yaml --out runs/distilled --init-from runs/pretrain/final.pt

The reviewed JSONL is a human-curated artifact; the teacher generator does not create it automatically. Keep a matching human-written SFT run as the control.

## 8. Logit distillation ablation

Token-level KL is available only for FilouLM teachers with the exact same tokenizer fingerprint. Compare:
- Control: hard-label SFT only, no teacher checkpoint.
- KD: same initialization, data, seed and schedule; teacher enabled.
- Sweep kd-alpha (for example 0.2 and 0.5) only after the control is stable.
- Keep temperature and top-k fixed in each paired comparison.

kd-top-k 64 approximates KL by grouping omitted tokens into one tail bucket; it is not identical to full-vocabulary KL. Do not assume it improves quality. The current trainer keeps teacher and student on the same device, so larger teachers may exceed an 8 GB GPU. Response-level distillation is the practical first choice with a larger Hugging Face teacher.

## 9. Required experiment report

Preserve:
- Git commit, config file and config SHA-256.
- Model parameter count and model/tokenizer fingerprints.
- Dataset manifest, source revisions, licenses and split hashes.
- Seed, optimizer, LR schedule, precision, batch, accumulation, context and updates.
- Hardware, GPU driver, CUDA/PyTorch versions, peak VRAM and wall-clock time.
- Train/validation loss, processed tokens and throughput.
- Generation settings, fixed sample prompts and outputs.
- Benchmark harness/version/task configs and raw JSON reports.
- Control identity and all deviations.

## 10. Promotion rule

Promote a candidate only if it improves the predeclared target metric against its paired control without unacceptable regressions in French, English, factuality, safety, latency, memory or stability. Use confidence intervals or repeated seeds where feasible. If evidence is inconclusive, keep the simpler baseline.
