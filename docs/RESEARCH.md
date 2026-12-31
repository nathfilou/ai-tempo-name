# Research methodology

## Research questions

1. Can a smaller base model retain useful general-purpose ability through careful data selection and training?
2. Does a Marlin-style recurrent reasoning procedure improve task performance at a useful compute cost?
3. Can inference compute be allocated adaptively without harming easy requests or creating unreliable confidence?
4. Which quantization settings provide the best quality / memory / speed trade-off on target devices?

## Required experiment record

Every experiment must record:

- Unique experiment ID and UTC timestamp.
- Git commit, code revision, and configuration.
- Base model identifier, exact revision, tokenizer, and license.
- Dataset identifiers, revisions, licenses, filtering, and split hashes.
- Training method, hyperparameters, seed, and checkpoint provenance.
- Hardware, driver, CUDA / framework versions, precision, and batch settings.
- Evaluation harness revision, prompt templates, decoding settings, and results.
- Peak VRAM / RAM, throughput, latency, and known limitations.

## Fair comparisons

- Compare models using the same dataset split, prompt format, decoding policy, and scoring implementation.
- Separate model-only results from results using tools, retrieval, extra samples, or recurrent inference.
- Report mean and variation where repeated runs are meaningful.
- Include negative results and regressions.
- Check benchmark contamination and avoid tuning directly on the final test set.

## Data governance

Do not add a dataset until its source, terms, license, permitted uses, and redistribution status are recorded. Remove personal data and secrets. Keep raw datasets and model weights out of Git; use approved external storage with checksums and version identifiers.

## Claims

A result is a hypothesis until independently reproduced. Throughput figures must specify hardware, batch size, sequence length, precision, and whether prompt processing or token generation is measured. Memory figures must distinguish weights, KV / recurrent state, runtime overhead, and peak allocation.
