# Human calibration of corpus quality

The linguistic score in `scripts/score_corpus_quality.py` is only a heuristic. This workflow checks whether it correlates with independent human judgments; it does not turn the score into a semantic model.

## 1. Export a blinded sample

Use the scored **training corpus only** or a separate calibration corpus. Never export validation/test benchmark material for training or threshold tuning.

```bash
python scripts/export_quality_review.py \
  --input data/curated/corpus.train.scored.jsonl \
  --output data/quality_eval/review.jsonl \
  --samples 200 --seed 42
```

The exporter samples across language/domain groups and removes all machine scores and warnings from the review file. It does not create human ratings.

## 2. Rating rubric (1–5)

Rate the document's usefulness as language-model training text, not whether you agree with its opinions.

| Score | Guidance |
|---|---|
| 1 | Unusable: corrupted, incoherent, mostly repetition, spam, or no meaningful content. |
| 2 | Weak: understandable fragments but major noise, missing context, or very poor structure. |
| 3 | Mixed: mostly understandable, some useful information, but notable ambiguity, repetition, or gaps. |
| 4 | Good: coherent, relevant, sufficiently informative, and mostly well structured. |
| 5 | Excellent: clear, coherent, informative, well organized, and valuable as a standalone example. |

Also consider language quality, completeness, redundancy, and whether the text contains enough context. Do not automatically penalize concise answers, dialogue, code, lists, poetry, or technical writing; judge them in their own context. A fluent falsehood can still be well-written, so factual verification and source licensing are separate checks.

Fill `human_quality` with an integer from 1 to 5. Use `reviewer_notes` to explain borderline or domain-specific decisions. Prefer two independent reviewers for a representative subset and resolve large disagreements before analysis.

## 3. Merge and evaluate the proxy

After rating, merge the blinded file back into the scored corpus. This restores machine scores without exposing them during review:

```bash
python scripts/merge_quality_reviews.py \
  --scored-input data/curated/corpus.train.scored.jsonl \
  --ratings-input data/quality_eval/review.jsonl \
  --output data/quality_eval/rated.jsonl
```

The merge validates every review ID against its text, rejects unknown documents and invalid ratings, and averages multiple ratings for the same document by default (`--aggregate median` is also available).

Then evaluate the merged file:

```bash
python scripts/evaluate_corpus_quality.py \
  --input data/quality_eval/rated.jsonl \
  --output data/quality_eval/report.json
```

The evaluator deliberately ignores rows with `human_quality: null`, so the merged file can retain the complete corpus while metrics use only documents that were actually reviewed. Rated rows must contain a valid machine score and matching review ID.

The report includes normalized MAE/RMSE, Pearson and Spearman correlations, an optional binary classification view (human score >= 4 vs proxy >= 0.6), and breakdowns by language/domain. Constant-valued groups have undefined correlation (`null`), not a fabricated zero.

## 4. Interpretation rules

- Aim for at least 100 rated documents overall and meaningful coverage of each important language/domain. Tiny subgroup metrics are descriptive only.
- Keep a final human-rated holdout that is not used to tune thresholds.
- Do not select a threshold from the same small sample used to claim success.
- Inspect false positives and false negatives manually, especially by language and domain.
- Report the rubric, reviewers, sample source, seed, counts, metrics, and limitations with every calibration.
- No automatic calibration is applied. A good correlation is evidence about ranking agreement only, not proof of truth, relevance, safety, licensing, or semantic understanding.

Do not commit raw/private datasets or identifiable personal data to the repository.


```bash
python scripts/merge_quality_reviews.py \\
  --scored-input data/curated/corpus.train.scored.jsonl \\
  --ratings-input data/quality_eval/review.jsonl \\
  --output data/quality_eval/rated.jsonl
```

The merge validates every review ID against its text, rejects unknown documents and invalid ratings, and averages multiple ratings for the same document by default (`--aggregate median` is also available). Then run the evaluator as shown above.