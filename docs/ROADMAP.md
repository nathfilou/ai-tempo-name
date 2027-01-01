# Research roadmap

The roadmap is evidence-driven. A phase is not complete because code exists; it is complete when its acceptance criteria are met and results are recorded.

## Phase 0 — Foundations (current)

- [x] Create repository and document project principles.
- [x] Establish a clean Python package, test, and configuration layout.
- [x] Add a JSONL evaluation harness, diagnostic task set, Hugging Face baseline runner, and fair-report comparator.
- [x] Integrate EleutherAI public benchmark harness, native FilouLM adapter and French benchmark tasks.
- [ ] Pin dataset revisions and archive benchmark task definitions for fully immutable reproduction.
- [ ] Record the available local and Colab hardware precisely.
- [ ] Select an experiment-tracking and artifact-storage convention.
- [ ] Create a model / dataset license register.

**Exit criteria:** a clean environment can run tests; experiment metadata has a stable schema; no large weights or private datasets are committed.

## Phase 1 — Literature and baseline reproduction

- Read the official Marlin paper, implementation, model card, and evaluation scripts.
- Write down exactly which parts are training-time, architecture-time, and inference-time.
- Reproduce at least one reported result where hardware and dependencies permit.
- Record any deviations and avoid comparing unlike benchmark protocols.
- Benchmark at least two small candidate base models on the same evaluation set.

**Exit criteria:** a reproducible baseline report with model revisions, prompts, datasets, hardware, precision, decoding settings, and measured memory / throughput.

## Phase 2 — Data and general capability

- Build a data-source register with license, language, domain, provenance, and filtering rules.
- Start with a small, high-quality, deduplicated and contamination-checked dataset.
- Establish supervised fine-tuning (SFT) before more complex optimization.
- Evaluate French, English, instruction following, factuality, math, coding, and reasoning separately.

**Exit criteria:** a documented data pipeline and an SFT checkpoint that improves a predeclared target without unacceptable regressions.

## Phase 3 — Marlin-style reasoning experiments

- First reproduce the reference mechanism as faithfully as possible.
- Keep a baseline without recurrent reasoning.
- Measure quality, latency, memory, and tokens / steps under matched conditions.
- Only then test changes to recurrent state, memory budget, stopping, and compute allocation.

**Exit criteria:** ablation results demonstrate which components help, for which tasks, and at what resource cost.

## Phase 4 — Adaptive compute

- Define a simple, measurable difficulty / compute policy.
- Compare fixed-budget and adaptive-budget inference.
- Include a cheap path for straightforward prompts and a bounded deeper path for harder prompts.
- Test calibration and failure cases; do not assume a router can reliably infer difficulty.

**Exit criteria:** adaptive inference improves a predeclared quality-resource metric over fixed-budget baselines.

## Phase 5 — Compression and deployment

- Compare BF16 / FP16, 8-bit, and 4-bit where supported.
- Measure actual peak VRAM, system RAM, load time, prompt processing, and generation speed.
- Test runtime compatibility rather than assuming it.
- Publish model cards with limitations and exact reproduction instructions.

## Phase 6 — Release

- Choose a project name and license.
- Publish code, configs, evaluation harness, data provenance, and permitted weights.
- Provide model cards and a clear comparison against the baseline.
- Never claim superiority without a fair, repeatable comparison.
