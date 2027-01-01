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

## Quality-ranked corpus balancing

After curation, balance the **training partition only**. Keep validation data untouched so its natural distribution remains a useful holdout:

```bash
python scripts/balance_corpus.py --input data/curated/corpus.train.jsonl --output data/curated/corpus.train.balanced.jsonl --report data/curated/balance_report.json --seed 42
python scripts/train_tokenizer.py --files data/curated/corpus.train.balanced.jsonl --vocab-size 8192 --output artifacts/tokenizer.json
python scripts/prepare_data.py --train-input data/curated/corpus.train.balanced.jsonl --val-input data/curated/corpus.validation.jsonl --tokenizer artifacts/tokenizer.json --output-dir data/pretrain
```

By default, the selector keeps the largest subset that can meet equal proportions across the languages actually present. It ranks candidates within each group using a transparent heuristic based on alphabetic ratio, word count, repetition and the upstream language-confidence score. It never oversamples. Use `--max-docs N` to cap the result and `--language-target fr=0.6,en=0.4` for custom proportions.

Domain counts are always reported. Add `--balance-domains` to balance language/domain combinations too, optionally specifying `--domain-target code=0.5,science=0.5`. This can discard substantial data when a combination is rare. Inspect the report before training. The score is not a factuality, usefulness, safety or license metric, and the inherited language detector remains heuristic.

## Linguistic quality annotation

Before balancing, optionally annotate the training partition with `scripts/score_corpus_quality.py`:

```bash
python scripts/score_corpus_quality.py --input data/curated/corpus.train.jsonl --output data/curated/corpus.train.scored.jsonl --report data/curated/semantic_quality_report.json
python scripts/balance_corpus.py --input data/curated/corpus.train.scored.jsonl --output data/curated/corpus.train.balanced.jsonl --report data/curated/balance_report.json --seed 42
```

The scorer adds `quality.semantic_quality_proxy`, component scores, document statistics and warning flags. By default it annotates without filtering. An optional `--min-semantic-score 0.45` applies a threshold, but this should only be used after manually reviewing representative samples and the report. The balancing ranker uses the proxy as 30% of its score when present; otherwise it retains its previous ranking.

Despite the name, this is **not genuine semantic understanding**: it uses lexical diversity, French/English function words, discourse connectors, sentence structure and repetition heuristics. It cannot identify false, irrelevant or misleading content reliably. Concise answers, dialogue, poetry, code and technical lists may be undervalued. Never use it as the sole filter or as a substitute for human review.
