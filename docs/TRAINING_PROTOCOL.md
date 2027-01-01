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

scripts/curate_corpus.py performs lightweight quality filtering, French/English heuristic language detection, exact deduplication and approximate near-deduplication (64-bit SimHash over word trigrams). It writes a full curated corpus plus deterministic train and validation JSONL files. Its split is per document, not per author/source group; if multiple documents from one author or source must stay together, create those grouped partitions externally and use prepare_data.py's explicit mode.

Example:

    python scripts/curate_corpus.py --input data/raw/*.jsonl --output data/curated/corpus.jsonl --report data/curated/report.json --val-ratio 0.02 --seed 42
    python scripts/train_tokenizer.py --files data/curated/corpus.train.jsonl --vocab-size 16384 --output artifacts/tokenizer.json
    python scripts/prepare_data.py --train-input data/curated/corpus.train.jsonl --val-input data/curated/corpus.validation.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/pretrain

Language detection is heuristic and can misclassify mixed, short or technical documents. SimHash can miss or falsely flag near-duplicates. Review report.json and sample documents manually; neither filtering nor hashes establish copyright, license, privacy, factuality or safety.

prepare_data.py's explicit mode also independently removes exact duplicates within each partition and rejects exact normalized duplicates crossing train/validation. Each run writes manifest.json beside train.bin and val.bin, recording input hashes/sizes, tokenizer hash/vocabulary, split method, document/token counts, output hashes and dtype. The legacy --input seeded split remains for quick pilots, but the strict workflow fits the tokenizer on train only.

## 4. Tokenizer and corpus preparation

The current CPU/GPU training profiles use a 16,384-token vocabulary, 512 hidden dimensions, 12 layers, 8 attention heads, 4 KV heads and a 1,024-token context (about 43.8 million parameters with tied embeddings). This is still a small experimental model, not a 20B-class model. Once a checkpoint exists, do not retrain or edit its tokenizer. Once a checkpoint exists, do not retrain or edit its tokenizer.

The tokenizer trainer accepts plain text and JSONL files. For the curated JSONL output, it extracts only the "text" field; always point it at the training partition only:

    python scripts/train_tokenizer.py --files data/curated/corpus.train.jsonl --vocab-size 16384 --output artifacts/tokenizer.json

Inspect token counts, document lengths, language/domain balance, duplicate rate and decoded samples. Verify EOS separates documents and no token ID exceeds the model vocabulary. Preserve corpus report.json, split hashes and the prepare_data manifest with the experiment.

## 5. Controlled pretraining pilot

Use configs/pretrain_pilot.yaml only for the first pipeline and data-quality pilot:
- 512 hidden dimension, 12 layers, 8 heads, 4 KV heads, 16,384 vocabulary, 1,024 context.
- Micro-batch 1 × gradient accumulation 32 = 32,768 tokens per optimizer update.
- 1,000 updates process at most about 32.8 million input tokens (actual next-token targets are one token fewer per sequence).
- Peak learning rate 3e-4, 50 warmup updates, cosine decay to 3e-5.
- BF16 when supported; otherwise FP16 on CUDA or FP32 on CPU.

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

## Corpus balance and selection

Run `scripts/balance_corpus.py` on the curated **training partition only**. Keep validation untouched to preserve a natural-distribution holdout. The default chooses the largest subset that can satisfy equal proportions across observed languages, using quality-ranked deterministic downsampling; no examples are duplicated. Custom language weights and optional joint language/domain balancing are available. Sparse strata can sharply reduce the retained corpus, so review the generated balance report and predeclare the target proportions.

The ranking score uses simple metadata (alphabetic ratio, length saturation, repetition and heuristic language confidence). It is only a selection heuristic. It does not assess correctness, usefulness, safety, author diversity or licensing. Record the input/output hashes and report with every experiment. Do not treat a higher mean score as proof of a better training dataset.

## Linguistic corpus quality annotation

Optionally run `scripts/score_corpus_quality.py` on the training partition before balancing. It adds a deterministic linguistic quality proxy, component breakdown, warning flags and corpus report; annotation is the default and does not discard data. Only apply a score threshold after manual review. The downstream balancing ranker incorporates the proxy at 30% weight when available. Validation remains unchanged.

This is not semantic understanding or factuality checking. The score is a weak proxy based on lexical diversity, function words, discourse connectors, sentence structure and repetition. Keep human sampling and source/license review mandatory.
