# Architecture research notes

## Current decision

Do not invent a new model architecture before understanding and reproducing the reference. The first implementation is an experiment harness, not a claim of a new architecture.

## Separate the system into layers

1. **Base language model:** tokenizer, embeddings, backbone, normalization, output head, and pretrained weights.
2. **Training:** supervised fine-tuning, preference / reward optimization if justified, and distillation.
3. **Reasoning procedure:** any recurrent latent-state or memory mechanism inspired by the Marlin work.
4. **Adaptive compute policy:** decides whether and how much additional inference compute to allocate.
5. **Serving runtime:** batching, cache / recurrent state lifecycle, quantization, and API.

These layers must be evaluated separately. An inference-time loop does not automatically improve the model's learned capabilities, and a larger context window is not the same as recurrent reasoning.

## Marlin investigation checklist

Before implementation, document from the primary source:

- Exact base checkpoint and revision.
- Exact recurrent-state / memory representation.
- What is cached, reused, projected, or updated between reasoning steps.
- Number and meaning of reasoning slots / steps.
- Training procedure and data.
- Inference-time changes and stopping behavior.
- Supported model families, sequence lengths, and runtimes.
- Evaluation protocol and hardware.

Reproduce the official setup as closely as practical. Label every deviation.

## Candidate model selection

Select a base only after checking:

- Model card, architecture, tokenizer, and exact weight revision.
- License and commercial / redistribution conditions.
- French and English baseline quality.
- Training support and hardware footprint.
- Context length and runtime support.
- Whether the reference reasoning method can actually be applied.

A model name or parameter count alone is not enough to choose a base.
