# Dataset provenance register

Complete this register before any long training run. A public download URL does not, by itself, grant permission to train on or redistribute a dataset. Keep the original license text and the exact dataset revision alongside the experiment artifacts.

## Sources

| Dataset / source | Exact revision or snapshot | Publisher / URL | License and training permission | Languages / domains | Retrieval date | Review |
|---|---|---|---|---|---|---|
| _Add a source_ | _Commit / version / snapshot_ | _URL_ | _Exact license + training rights_ | _FR/EN + domains_ | _YYYY-MM-DD_ | _Pending_ |

## Required checks per source

- [ ] The source and exact revision are identifiable and reproducible.
- [ ] The license/terms explicitly permit the intended model training use.
- [ ] Redistribution rights are recorded separately from training rights.
- [ ] Personal data, private conversations, credentials and secrets have been excluded or lawfully reviewed.
- [ ] Copyright, privacy, safety and provenance checks are documented.
- [ ] Benchmark evaluation/test data and answer keys are excluded.
- [ ] Language/domain distribution and document counts are recorded.
- [ ] Deduplication, normalization, filtering and split rules are recorded.
- [ ] A human sample review has been completed.

## Experiment snapshot

For every run, preserve the dataset manifest, source revisions, license evidence, tokenizer SHA-256, train/validation hashes, model config, Git commit, seed, runtime versions, training logs and evaluation reports. Do not place raw corpora or model weights in this Git repository.
