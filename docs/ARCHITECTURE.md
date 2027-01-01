# Architecture status

## Implemented baseline

FilouLM currently uses a pre-norm decoder-only Transformer:
- Token embedding and optional tied output projection.
- RoPE with precomputed cosine/sine tables.
- Grouped-query attention (GQA) through PyTorch SDPA.
- RMSNorm and SwiGLU feed-forward blocks.
- Residual projections initialized with depth-aware scaling.
- Optional non-reentrant activation checkpointing during training.
- Incremental key/value cache during autoregressive generation.
- FP32 accumulation inside RMSNorm and mixed-precision support in the trainer.

## Why these choices

GQA reduces the number of key/value heads and the size of the inference cache. SDPA delegates attention kernel selection to PyTorch, which can use fused CUDA implementations when the device, dtype, and tensor shapes permit. KV caching avoids recomputing the entire prefix for every generated token. RMSNorm and SwiGLU are widely used, well-understood components that form a strong baseline without claiming a novel architecture.

## Important limits

This implementation is a clean research baseline, not a finished competitive language model. It has no trained weights, no demonstrated benchmark results, no long-context extrapolation, no speculative decoding, no MoE, and no validated recurrent reasoning mechanism. The quality of a language model depends heavily on data, tokenization, training compute, and post-training—not only on the Transformer block.

## Required validation before scaling

1. Run unit tests, including full-sequence versus cached-token logits equivalence.
2. Benchmark SDPA/GQA on the actual target GPU; backend support varies by PyTorch version and hardware.
3. Measure peak allocated/reserved VRAM, tokens/second, and validation loss.
4. Compare tied and untied embeddings and multiple GQA ratios.
5. Establish a pretrained open-weight baseline before deciding whether training from scratch is a sensible use of compute.
6. Only add recurrent reasoning or adaptive compute as isolated, ablated experiments with a fixed evaluation suite.

## Scaling policy

Do not infer model quality from parameter count. Keep the smoke-test configuration separate from any production-scale configuration. Increase depth, width, vocabulary, and context only after measured memory/throughput and data-quality checks.
