# Sequence-level knowledge distillation

FilouAI's first distillation stage uses a larger teacher model to produce high-quality demonstrations. The compact FilouLM student then learns from those demonstrations with the existing assistant-only SFT loss.

This is sequence-level knowledge distillation (also called response distillation), not logit-level KD. It does not require the teacher and student to share a tokenizer or vocabulary.

## 1. Prepare a prompt pool

Create a JSONL file with one prompt per line:

```json
{"prompt":"Explique la photosynthèse à un élève de 12 ans."}
{"prompt":"Écris une fonction Python qui trie une liste et explique sa complexité."}
{"messages":[{"role":"system","content":"Réponds en français, avec précision."},{"role":"user","content":"Quelle différence entre TCP et UDP ?"}]}
```

Start with the included bilingual seed pool (52 original prompts in `data/distillation_prompts_seed.jsonl`), then expand it into a broad, balanced, licensed prompt pool covering French and English, factual explanation, coding, mathematics, summarization, writing, reasoning, and multi-turn instruction following. Avoid private data, secrets, benchmark answer leakage, and prompts whose answers cannot legally be used for training.

## 2. Generate teacher demonstrations

For a local Ollama model, no Transformers installation is needed. Make sure Ollama is running and the model is already available locally:

```bash
python scripts/generate_teacher_data.py \
  --backend ollama \
  --teacher YOUR_OLLAMA_MODEL_TAG \
  --prompts data/distillation_prompts_seed.jsonl \
  --out data/distillation/teacher.jsonl \
  --max-new-tokens 512
```

The Ollama backend calls the local `/api/chat` endpoint, saves each completed response immediately, and supports `--resume`. Use a general instruction model for the broad prompt pool; a coder model is best reserved for coding-focused prompts.

For Hugging Face teachers, install the optional runtime:

```bash
pip install "transformers>=4.45" accelerate
```

Choose a teacher model that your available GPU/CPU can actually load. Then run:

```bash
python scripts/generate_teacher_data.py \
  --prompts data/distillation_prompts_seed.jsonl \
  --teacher YOUR_TEACHER_MODEL_ID \
  --out data/distillation/teacher.jsonl \
  --max-new-tokens 512 \
  --batch-size 1
```

For an interrupted run, add `--resume`; existing prompt hashes are skipped. The script records the teacher ID, generation settings and prompt hash. Run the deterministic structural gate, then manually review accepted answers for correctness, relevance, safety and language quality. The gate rejects malformed, duplicate, very short and highly repetitive samples; it cannot verify facts or safety. Teacher outputs are not automatically true.

## 3. Prepare the student training files

Use the student's tokenizer and the existing SFT data preparation:

```bash
python scripts/filter_distillation_data.py \
  --input data/distillation/teacher.jsonl \
  --accepted data/distillation/teacher_candidates.jsonl \
  --rejected data/distillation/teacher_rejected.jsonl \
  --report data/distillation/filter_report.json

# After manually reviewing teacher_reviewed.jsonl:
python scripts/prepare_sft_data.py \
  --input data/distillation/teacher_candidates.jsonl \
  --tokenizer artifacts/tokenizer.json \
  --output-dir data/distillation/encoded
```

Copy the resulting train/validation token and label paths into a copy of `configs/sft.yaml` (or create a dedicated config). Keep the student model configuration identical to the base checkpoint.

## 4. Train the student

```bash
python scripts/train.py \
  --config configs/distill.yaml \
  --out runs/distilled \
  --init-from runs/pretrain/final.pt
```

Use `configs/distill.yaml` for the GPU profile or `configs/distill_cpu.yaml` for the CPU profile. The selected config must match the base checkpoint architecture. Set the data paths to:
- `data.train_bin: data/distillation/encoded/train.bin`
- `data.val_bin: data/distillation/encoded/val.bin`
- `data.train_labels_bin: data/distillation/encoded/train_labels.bin`
- `data.val_labels_bin: data/distillation/encoded/val_labels.bin`

Use a smaller learning rate than pretraining, inspect validation loss, and compare the distilled student against the same base student on held-out prompts and public benchmarks. Never evaluate on prompts or answers used to generate the training set.

## What this method does and does not do

It transfers teacher behavior through generated text. It can teach answer structure, explanations, instruction following and examples of problem solving. It cannot transfer the teacher's full probability distribution, hidden activations or all latent knowledge. The teacher may hallucinate, so data filtering and independent evaluation are essential.

## 5. Optional token-level logit distillation (KL)\n\nFor a FilouLM teacher checkpoint, training also supports temperature-scaled token-level KL divergence. Unlike response distillation, this transfers the teacher's next-token probability distribution at each input position. The teacher is frozen and evaluated without gradients.\n\n**Important:** this mode is only valid when teacher and student use the exact same tokenizer and token-to-ID mapping, not merely the same vocabulary size. The current checkpoint format does not store a tokenizer fingerprint, so verify this manually before running. The teacher must also support at least the student's context length.\n\n```bash\npython scripts/train.py \\\n  --config configs/distill.yaml \\\n  --out runs/logit-distilled \\\n  --init-from runs/pretrain/final.pt \\\n  --teacher-checkpoint runs/teacher/final.pt \\\n  --kd-alpha 0.5 \\\n  --kd-temperature 2.0\n```\n\n`--kd-alpha` blends hard-label SFT loss and soft-target KL loss; `0` disables the teacher contribution and `1` uses only KL. The default temperature is `2.0`. With assistant-only labels, KL is applied only at supervised assistant positions; otherwise it is applied to every position. The teacher checkpoint must be a FilouLM checkpoint with its `model`, `config`, and `tokenizer_sha256` entries. The trainer writes the tokenizer SHA-256 fingerprint into new checkpoints and refuses logit distillation if it is missing or different. Recreate the teacher checkpoint with this version of the trainer if it predates the fingerprint.\n\nBy default, `--kd-top-k 64` uses a compressed target: the teacher's 64 most likely token IDs and probabilities plus one bucket for the remaining probability mass. The trainer compresses the teacher output and releases the full teacher logits before running the student forward pass, reducing peak VRAM use. This is an approximation of full-vocabulary KL; increase `--kd-top-k` for a closer approximation, or set `--kd-top-k 0` for exact full-vocabulary KL at higher memory cost. Top-k mode still needs a full student log-softmax and a temporary full teacher output during the teacher forward pass. Do not claim a quality gain until controlled evaluations demonstrate one.
