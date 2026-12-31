"""EleutherAI lm-evaluation-harness adapter for native FilouLM checkpoints.

Install the optional public-evaluation dependencies before importing this module.
"""
from __future__ import annotations

import math
from pathlib import Path
import warnings

import torch
import torch.nn.functional as F
from lm_eval.api.model import TemplateLM
from tokenizers import Tokenizer

from filouai.model import FilouLM, ModelConfig


class FilouLMEval(TemplateLM):
    """Single-device, unbatched adapter for the native FilouLM architecture."""

    def __init__(
        self,
        checkpoint: str,
        tokenizer: str = "artifacts/tokenizer.json",
        device: str | None = None,
        dtype: str = "auto",
    ):
        super().__init__()
        self.checkpoint_path = Path(checkpoint)
        self.tokenizer_path = Path(tokenizer)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(self.tokenizer_path)

        self._device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        state = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if "config" not in state or "model" not in state:
            raise ValueError("Checkpoint must contain 'config' and 'model' entries")
        self.config = ModelConfig(**state["config"])
        self.max_length = self.config.max_seq_len
        self.model = FilouLM(self.config)
        self.model.load_state_dict(state["model"], strict=True)

        dtype = dtype.lower()
        if dtype == "auto":
            dtype = (
                "bf16" if self._device.type == "cuda"
                and torch.cuda.is_bf16_supported()
                else "fp16" if self._device.type == "cuda"
                else "fp32"
            )
        dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        if dtype not in dtype_map:
            raise ValueError("dtype must be auto, fp32, fp16 or bf16")
        if self._device.type == "cpu" and dtype != "fp32":
            raise ValueError("CPU evaluation currently requires fp32")
        if dtype == "bf16" and self._device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bfloat16")
        self.model.to(device=self._device, dtype=dtype_map[dtype]).eval()
        self.dtype_name = dtype
        self._warned_context_truncation = False

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        vocab = self.tokenizer.get_vocab()
        self._bos_id = vocab.get("[BOS]")
        self._eos_id = vocab.get("[EOS]")
        if self._bos_id is None or self._eos_id is None:
            raise ValueError("Tokenizer must define [BOS] and [EOS] special tokens")
        if self.tokenizer.get_vocab_size() != self.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab size {self.tokenizer.get_vocab_size()} does not match "
                f"checkpoint vocab_size {self.config.vocab_size}"
            )
        self._tokenizer_name = (
            f"filou-tokenizer:{self.tokenizer_path.resolve()}"
        )

    @property
    def eot_token_id(self) -> int:
        return int(self._eos_id)

    @property
    def prefix_token_id(self) -> int:
        return int(self._bos_id)

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer_name

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        # The project tokenizer has no post-processor: special tokens are added
        # explicitly by the harness adapter, not implicitly by tokenization.
        return self.tokenizer.encode(
            string, add_special_tokens=bool(add_special_tokens)
        ).ids

    def _score_ids(self, context_ids: list[int], continuation_ids: list[int]):
        if not continuation_ids:
            return 0.0, True
        if not context_ids:
            context_ids = [self.prefix_token_id]
        if len(context_ids) >= self.max_length and not self._warned_context_truncation:
            warnings.warn(
                "Benchmark context reaches/exceeds FilouLM max_seq_len; left context is "
                "slid/truncated, so few-shot prompts may not fully fit.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_context_truncation = True
        all_ids = context_ids + continuation_ids
        target_start = len(context_ids)
        total_logprob = 0.0
        all_greedy = True

        while target_start < len(all_ids):
            window_start = max(0, target_start - (self.max_length - 1))
            window_end = min(len(all_ids), window_start + self.max_length)
            if window_end <= target_start:
                raise RuntimeError("Unable to construct a causal scoring window")
            input_ids = torch.tensor(
                [all_ids[window_start:window_end - 1]],
                dtype=torch.long, device=self._device,
            )
            target_ids = torch.tensor(
                all_ids[window_start + 1:window_end],
                dtype=torch.long, device=self._device,
            )
            with torch.inference_mode():
                logits, _ = self.model(input_ids)
                offset = target_start - (window_start + 1)
                count = window_end - target_start
                selected = logits[0, offset:offset + count].float()
                log_probs = F.log_softmax(selected, dim=-1)
                token_log_probs = log_probs.gather(
                    -1, target_ids[-count:].unsqueeze(-1)
                ).squeeze(-1)
                greedy_ids = selected.argmax(dim=-1)
            total_logprob += float(token_log_probs.sum().item())
            all_greedy = all_greedy and bool(
                torch.equal(greedy_ids, target_ids[-count:])
            )
            target_start += count

        return total_logprob, all_greedy

    def _loglikelihood_tokens(self, requests, **kwargs):
        results = []
        for _, context_ids, continuation_ids in requests:
            results.append(self._score_ids(context_ids, continuation_ids))
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        results = []
        for request in requests:
            text = request.args[0]
            token_ids = self.tok_encode(text, add_special_tokens=False)
            score, _ = self._score_ids([self.prefix_token_id], token_ids)
            results.append(score)
        return results

    @staticmethod
    def _truncate_at_stop(text: str, until) -> str:
        if isinstance(until, str):
            until = [until]
        positions = [text.find(stop) for stop in (until or []) if stop and stop in text]
        return text[:min(positions)] if positions else text

    def generate_until(self, requests, disable_tqdm=False):
        outputs = []
        for request in requests:
            context, gen_kwargs = request.args
            gen_kwargs = dict(gen_kwargs or {})
            until = gen_kwargs.pop("until", [])
            max_new_tokens = int(
                gen_kwargs.pop("max_gen_toks", gen_kwargs.pop("max_new_tokens", 256))
            )
            temperature = float(gen_kwargs.pop("temperature", 0.0))
            top_k = int(gen_kwargs.pop("top_k", 0) or 0)
            # Harness configs may include Transformers-only options. Reject
            # unsupported non-default sampling rather than silently misreport.
            do_sample = gen_kwargs.pop("do_sample", temperature > 0)
            if gen_kwargs:
                unsupported = ", ".join(sorted(gen_kwargs))
                raise ValueError(f"Unsupported FilouLM generation options: {unsupported}")
            if do_sample and temperature <= 0:
                raise ValueError("do_sample=True requires temperature > 0")
            if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0:
                raise ValueError("Invalid generation settings")
            if do_sample:
                raise ValueError(
                    "The native FilouLM benchmark adapter currently supports greedy decoding only"
                )

            encoded = self.tok_encode(context)
            if len(encoded) > self.max_length and not self._warned_context_truncation:
                warnings.warn(
                    "Generation prompt exceeds FilouLM max_seq_len and will be left-truncated.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_context_truncation = True
            if not encoded:
                encoded = [self.prefix_token_id]
            encoded = encoded[-self.max_length:]
            input_ids = torch.tensor(
                [encoded], dtype=torch.long, device=self._device
            )
            with torch.inference_mode():
                generated = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    top_k=top_k,
                    eos_token_id=self.eot_token_id,
                )
            completion = self.tokenizer.decode(
                generated[0, len(encoded):].tolist(),
                skip_special_tokens=True,
            )
            outputs.append(self._truncate_at_stop(completion, until))
        return outputs

    def get_model_info(self):
        return {
            "filou_checkpoint": str(self.checkpoint_path.resolve()),
            "filou_tokenizer": str(self.tokenizer_path.resolve()),
            "filou_parameters": self.model.parameter_count(),
            "filou_context_length": self.max_length,
            "filou_dtype": self.dtype_name,
        }
