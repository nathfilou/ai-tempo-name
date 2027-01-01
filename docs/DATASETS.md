# Dataset provenance register

Add one entry per dataset or generated data source before using it.

| Dataset / source | Revision / URL | License and terms | Languages / domains | Processing | Split / checksum | Approved use |
|---|---|---|---|---|---|---|
| _None registered yet_ | | | | | | |

## Rules

- Verify the original source and current terms; do not infer a license from a mirror.
- Record whether training, evaluation, and redistribution are permitted.
- Keep evaluation sets separate from training and tuning data.
- Deduplicate and document filtering.
- Do not commit raw datasets, personal data, credentials, or private conversations.
- For synthetic data, record the teacher model, revision, prompt recipe, generation date, and applicable terms.

## Local corpus preparation

The repository includes `scripts/curate_corpus.py` for preparing candidate French/English text. It applies minimum-length, alphabetic-ratio and repetition filters, heuristic language identification, exact normalization and approximate SimHash near-deduplication. It writes:
- A complete curated JSONL corpus.
- Deterministic per-document train and validation JSONL partitions.
- A report with input/output SHA-256 hashes, document counts, language counts, domain counts (from optional JSONL `domain` or `category` metadata), rejection reasons and limitations.

Example:

```bash
python scripts/curate_corpus.py --input data/raw/*.jsonl --output data/curated/corpus.jsonl --report data/curated/report.json
```

This tool does not approve any dataset. Register every source above only after a human has verified its publisher, revision, license, permitted training use, privacy and redistribution terms. Heuristic language labels and SimHash matches must be sampled manually. If documents from the same author/source must remain in one partition, split by that group externally rather than using the built-in per-document split.
