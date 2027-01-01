# Dataset provenance register

The one-cell Colab workflow uses a bounded Hugging Face streaming registry. It pins each dataset to the resolved Hub commit SHA and writes the actual revision, declared license, source/config/split, purpose and selected row count to `data/streamed/sources.json`. This manifest is part of every experiment record.

## Automatic Colab sources

| Dataset | Streamed selection | Purpose | Declared license |
|---|---|---|---|
| [OpenLLM-France/Luciole-Training-Dataset](https://huggingface.co/datasets/OpenLLM-France/Luciole-Training-Dataset) | `full` config, `fr` and `en` splits | Pretraining text | CC BY-SA 4.0 |
| Luciole | `Aya` and `Claire` configs, French and English splits | SFT only when assistant messages exist | CC BY-SA 4.0 |
| [OpenLLM-France/Translation-Instruct](https://huggingface.co/datasets/OpenLLM-France/Translation-Instruct) | `train` | Translation/instruction SFT | CC BY-SA 4.0 |
| User-provided JSON/JSONL already in Drive `FilouAI/raw` | Alpaca `instruction/input/output` or `messages` records | SFT | Must be checked by the user |

The workflow streams a configurable bounded sample (default: 25,000 Luciole documents per language and 12,000 conversations per SFT source). It does not download the full multi-terabyte Luciole collection. The Hugging Face Datasets streaming API is used so examples are processed incrementally.

The pretraining and SFT corpora are kept separate:
- Continuous text from Luciole is curated, language-balanced, tokenized and used for next-token pretraining.
- Translation and chat examples are retained only if they contain assistant messages. They are passed through `prepare_sft_data.py`, which masks user/system tokens and supervises assistant responses only.
- Alpaca JSON/JSONL files already stored in Drive are automatically converted to conversation records for SFT. No upload prompt appears unless `UPLOAD_LOCAL_FILES=True` is selected in the Colab cell.

## Important limitations and rights review

- A dataset card's declared license is recorded as provenance, not independently verified legal advice. Luciole aggregates many underlying sources; check its current card and source-level terms before commercial use or redistribution.
- CC BY-SA 4.0 and ODC-BY have attribution/share-alike or database obligations that must be assessed for the intended distribution and jurisdiction.
- The language split comes from the upstream dataset; it is not an independent language-quality guarantee.
- Streaming limits control how many examples are processed, not the quality or factual correctness of those examples.
- The heuristic quality score is not a fact checker, semantic evaluator, safety classifier or license checker.
- Do not train on private messages, personal data, credentials, benchmark answers or material without training rights.

## Local corpus preparation

For additional local corpora, use `scripts/curate_corpus.py`:

```bash
python scripts/curate_corpus.py --input data/raw/*.jsonl --output data/curated/corpus.jsonl --report data/curated/report.json
```

It applies minimum-length, alphabetic-ratio and repetition filters, heuristic French/English identification, exact normalization and approximate SimHash near-deduplication. It writes deterministic train/validation JSONL partitions and a report. Sample the results manually.

## Reproducibility

Each Colab experiment records:
- Hub commit SHA, dataset config, split, declared license and purpose;
- per-source row counts and streaming limits;
- corpus/tokenizer hashes and model configuration;
- checkpoint and evaluation report in Google Drive.

Raw datasets and model weights must not be committed to Git.
