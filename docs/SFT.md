# Supervised fine-tuning (SFT)

The project supports conversation-style SFT using assistant-only loss masking.

## Prepare data

Create UTF-8 JSONL records using either format:

```json
{"messages":[{"role":"system","content":"Tu es un assistant utile."},{"role":"user","content":"Explique les fractions."},{"role":"assistant","content":"Une fraction représente une partie d'un tout."}]}
{"instruction":"Traduis en anglais","input":"Bonjour","output":"Hello"}
```

Each JSONL line is one independent conversation. Use only data whose license and terms permit model training. Remove personal data, credentials, private messages, benchmark answers, and duplicated examples. Keep evaluation data out of training.

Train or reuse a tokenizer that includes the exact special tokens `[BOS]` and `[EOS]`, then run:

```bash
python scripts/prepare_sft_data.py --input data/raw/sft.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/sft
python scripts/train.py --config configs/sft.yaml --out runs/sft
```

The preparation step deduplicates normalized conversations and splits by conversation before tokenization. It writes token streams and parallel int32 label streams. Prompt, system, user and tool tokens are labelled `-100`; assistant response tokens and their EOS markers are supervised. The training loop samples windows containing assistant targets so masked-only windows do not waste updates.

## Important

SFT teaches response format, instruction following and conversational behavior; it does not create broad knowledge from nothing. A randomly initialized small model trained only on a small SFT file will not become a capable assistant. First establish a clean, sufficiently large pretraining corpus and a validated base checkpoint, then fine-tune it with diverse, high-quality conversations. Use held-out validation and the public benchmark workflow to detect overfitting and regressions.
