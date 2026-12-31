# FilouAI (working name)

> Compact general-purpose language-model research project. The project name is temporary.

**Status:** first trainable architecture and Colab pipeline committed; no checkpoint has been trained or validated yet.

## Goal

Build a compact language model with strong quality per parameter and per unit of compute. French and English are priorities. Quality claims will require reproducible evaluations against public baselines.

## Current implementation

The first experimental model is a decoder-only Transformer with:
- Rotary positional embeddings (RoPE)
- Grouped-query attention (GQA)
- RMSNorm and SwiGLU
- PyTorch scaled-dot-product attention (SDPA)
- Optional tied token embeddings
- Autoregressive generation

The starter configuration is intentionally small for pipeline validation. It is **not** a capable assistant yet. Training from scratch requires a large, clean, licensed corpus; a tiny upload only verifies that the pipeline runs.

## Quick start

Python 3.11+:

```bash
pip install -e .
python scripts/train_tokenizer.py --files data/raw/corpus.txt --vocab-size 8192
python scripts/prepare_data.py --input data/raw/corpus.txt
python scripts/train.py --config configs/tiny.yaml --out runs/tiny
python scripts/generate.py --checkpoint runs/tiny/final.pt --prompt "Bonjour"
```

A ready-to-open Colab notebook is at [notebooks/01_train_filou_colab.ipynb](notebooks/01_train_filou_colab.ipynb). Select a GPU runtime first. Do not commit datasets or model weights to Git.

## Research discipline

- Reproduce reference methods from primary papers and official code before claiming a Marlin-style implementation.
- Keep model quality, reasoning methods, and adaptive compute experiments separate.
- Record dataset provenance, license, preprocessing, configuration, seed, hardware, loss, throughput, and memory.
- Compare models with identical prompts, tokenization rules, evaluation sets, and hardware.
- No claims of matching larger models without evidence.

## Next milestones

1. Validate the training pipeline on a small licensed corpus.
2. Build a robust dataset registry and evaluation harness.
3. Establish a strong pretrained baseline before investing in large-scale pretraining from scratch.
4. Investigate distillation, recurrent reasoning, adaptive compute, and quantization as measurable experiments.

See [ROADMAP](docs/ROADMAP.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [DATASETS](docs/DATASETS.md), and [RESEARCH](docs/RESEARCH.md).

## License

No project license has been selected yet. All rights are reserved by default until one is added.
