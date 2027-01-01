"""FilouLM: compact decoder-only Transformer research implementation.

RoPE, GQA, RMSNorm, SwiGLU, SDPA and incremental KV-cache decoding.
This is an experimental architecture; no pretrained weights are included.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    max_seq_len: int = 2048
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    multiple_of: int = 128
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        dimensions = (self.max_seq_len, self.dim, self.n_layers,
                      self.n_heads, self.n_kv_heads)
        if any(value <= 0 for value in dimensions):
            raise ValueError("model dimensions must be positive")
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.dim // self.n_heads) % 2:
            raise ValueError("head dimension must be even for RoPE")
        if self.multiple_of <= 0:
            raise ValueError("multiple_of must be positive")
        if self.norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("norm_eps and rope_theta must be positive")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Compute the second moment in FP32 even under mixed precision.
        inv_rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * inv_rms.to(dtype=x.dtype)) * self.weight


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.dim // cfg.n_heads
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def _sdpa(self, q, k, v, attn_mask, is_causal):
        kwargs = {
            "attn_mask": attn_mask,
            "dropout_p": self.dropout if self.training else 0.0,
            "is_causal": is_causal,
        }
        if self.n_heads == self.n_kv_heads:
            return F.scaled_dot_product_attention(q, k, v, **kwargs)

        # Prefer native GQA. Some PyTorch/backend combinations expose the
        # argument but cannot execute it, so retry with explicitly expanded KV.
        try:
            return F.scaled_dot_product_attention(
                q, k, v, enable_gqa=True, **kwargs
            )
        except (TypeError, RuntimeError):
            repeat = self.n_heads // self.n_kv_heads
            expanded_k = k.repeat_interleave(repeat, dim=1)
            expanded_v = v.repeat_interleave(repeat, dim=1)
            return F.scaled_dot_product_attention(q, expanded_k, expanded_v, **kwargs)

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        past_len = 0
        if past_key_value is not None:
            old_k, old_v = past_key_value
            past_len = old_k.size(-2)
            if old_k.shape[:2] != (batch, self.n_kv_heads):
                raise ValueError("KV cache batch/head dimensions do not match input")
            if old_k.shape != old_v.shape or old_k.size(-1) != self.head_dim:
                raise ValueError("Invalid KV cache tensor shapes")
            if old_k.device != k.device or old_k.dtype != k.dtype:
                raise ValueError("KV cache device/dtype does not match model input")
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)

        total_len = past_len + seq
        if past_len:
            # SDPA's is_causal=True uses an upper-left triangular mask, which
            # is wrong for a multi-token query appended to a non-empty cache.
            query_positions = torch.arange(past_len, total_len, device=x.device)
            key_positions = torch.arange(total_len, device=x.device)
            causal_mask = key_positions[None, :] <= query_positions[:, None]
            y = self._sdpa(q, k, v, causal_mask[None, None, :, :], False)
        else:
            y = self._sdpa(q, k, v, None, True)

        present = (k, v) if use_cache else None
        y = y.transpose(1, 2).contiguous().view(batch, seq, -1)
        result = self.o_proj(y)
        return (result, present) if use_cache else result


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(8 * cfg.dim / 3)
        hidden = cfg.multiple_of * ((hidden + cfg.multiple_of - 1) // cfg.multiple_of)
        self.gate = nn.Linear(cfg.dim, hidden, bias=False)
        self.up = nn.Linear(cfg.dim, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        if use_cache:
            attn_out, present = self.attn(
                self.attn_norm(x), cos, sin,
                past_key_value=past_key_value, use_cache=True,
            )
            x = x + attn_out
            return x + self.ffn(self.ffn_norm(x)), present
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.ffn(self.ffn_norm(x))


class FilouLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.ffn.down.weight, mean=0.0, std=residual_std)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        head_dim = cfg.dim // cfg.n_heads
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        positions = torch.arange(cfg.max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None, past_key_values=None, use_cache=False):
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("KV cache must contain one entry per Transformer layer")

        seq = input_ids.size(1)
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        total_len = past_len + seq
        if total_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {total_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        x = self.tok_embeddings(input_ids)
        cos = self.rope_cos[past_len:total_len].to(device=x.device, dtype=x.dtype)
        sin = self.rope_sin[past_len:total_len].to(device=x.device, dtype=x.dtype)
        presents = [] if use_cache else None

        for index, layer in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[index]
            if self.config.gradient_checkpointing and self.training and not use_cache:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            elif use_cache:
                x, present = layer(x, cos, sin, past_key_value=past, use_cache=True)
                presents.append(present)
            else:
                x = layer(x, cos, sin)

        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            # -100 marks prompt / non-assistant tokens during supervised fine-tuning.
            # PyTorch ignores them, so the model learns to generate answers rather
            # than imitate user and system messages.
            if not torch.any(targets != -100):
                raise ValueError("targets must contain at least one supervised token (not -100)")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        if use_cache:
            return logits, loss, tuple(presents)
        return logits, loss

    @torch.no_grad()
    def generate(
        self, input_ids, max_new_tokens=100, temperature=0.8, top_k=50,
        eos_token_id=None, top_p=1.0, repetition_penalty=1.0,
    ):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if top_k is not None and (not isinstance(top_k, int) or top_k < 0):
            raise ValueError("top_k must be a non-negative integer or None")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be finite and in (0, 1]")
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be finite and positive")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if max_new_tokens == 0:
            return input_ids

        was_training = self.training
        self.eval()
        try:
            context_ids = input_ids[:, -self.config.max_seq_len:]
            generated_tokens = []
            logits, _, cache = self(context_ids, use_cache=True)
            for step in range(max_new_tokens):
                next_logits = logits[:, -1, :]
                if temperature == 0:
                    next_id = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if repetition_penalty != 1.0:
                        seen = torch.zeros_like(next_logits, dtype=torch.bool)
                        seen.scatter_(1, context_ids, True)
                        penalized = torch.where(
                            next_logits < 0,
                            next_logits * repetition_penalty,
                            next_logits / repetition_penalty,
                        )
                        next_logits = torch.where(seen, penalized, next_logits)
                    if top_k:
                        k = min(int(top_k), next_logits.size(-1))
                        threshold = torch.topk(next_logits, k, dim=-1).values[:, -1, None]
                        next_logits = next_logits.masked_fill(
                            next_logits < threshold, -float("inf")
                        )
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            next_logits, descending=True, dim=-1
                        )
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cumulative_probs = sorted_probs.cumsum(dim=-1)
                        remove = (cumulative_probs - sorted_probs) >= top_p
                        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
                        filtered_logits = torch.full_like(next_logits, -float("inf"))
                        next_logits = filtered_logits.scatter(1, sorted_indices, sorted_logits)
                    next_id = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
                generated_tokens.append(next_id)
                if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                    break
                context_ids = torch.cat((context_ids, next_id), dim=1)
                if step + 1 < max_new_tokens:
                    if context_ids.size(1) > self.config.max_seq_len:
                        context_ids = context_ids[:, -self.config.max_seq_len:]
                        logits, _, cache = self(context_ids, use_cache=True)
                    else:
                        logits, _, cache = self(
                            next_id, past_key_values=cache, use_cache=True
                        )
            return torch.cat((input_ids, *generated_tokens), dim=1)
        finally:
            if was_training:
                self.train()

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())



def distillation_kl_loss(student_logits, teacher_logits, temperature=2.0, mask=None):
    """Token-level KL(student || teacher target) with numerically stable FP32 math."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
    per_token = F.kl_div(student, teacher, reduction="none").sum(dim=-1)
    if mask is not None:
        if mask.shape != per_token.shape:
            raise ValueError("distillation mask must match [batch, sequence]")
        mask = mask.to(device=per_token.device, dtype=per_token.dtype)
        if not torch.any(mask > 0):
            raise ValueError("distillation mask must select at least one token")
        loss = (per_token * mask).sum() / mask.sum()
    else:
        loss = per_token.mean()
    return loss * (temperature ** 2)


def distillation_topk_kl_loss(student_logits, teacher_logits, temperature=2.0, top_k=64, mask=None):
    """Approximate KL with teacher top-k tokens and one aggregate tail bucket."""
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student and teacher logits must have identical [batch, seq, vocab] shapes")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    vocab_size = student_logits.size(-1)
    if not isinstance(top_k, int) or not 1 <= top_k < vocab_size:
        raise ValueError(f"top_k must be an integer in [1, {vocab_size - 1}]")

    with torch.no_grad():
        scaled = teacher_logits.float() / temperature
        values, ids = torch.topk(scaled, k=top_k, dim=-1)
        top_log_probs = values - torch.logsumexp(scaled, dim=-1, keepdim=True)
        top_probs = top_log_probs.exp()
        tail_prob = (1.0 - top_probs.sum(dim=-1)).clamp_min(1e-8)

    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    selected_log_probs = student_log_probs.gather(-1, ids)
    selected_probs = selected_log_probs.exp()
    student_tail = (1.0 - selected_probs.sum(dim=-1)).clamp_min(1e-8)
    per_token = (top_probs * (top_log_probs - selected_log_probs)).sum(-1)
    per_token += tail_prob * (tail_prob.log() - student_tail.log())

    if mask is not None:
        if mask.shape != per_token.shape:
            raise ValueError("distillation mask must match [batch, sequence]")
        weights = mask.to(device=per_token.device, dtype=per_token.dtype)
        if not torch.any(weights > 0):
            raise ValueError("distillation mask must select at least one token")
        loss = (per_token * weights).sum() / weights.sum().clamp_min(1)
    else:
        loss = per_token.mean()
    return loss * (temperature ** 2)


def compress_teacher_logits(teacher_logits, temperature=2.0, top_k=64):
    """Compress teacher logits to top-k IDs/log-probabilities and one tail mass."""
    if teacher_logits.ndim != 3:
        raise ValueError("teacher logits must have shape [batch, sequence, vocabulary]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    vocab_size = teacher_logits.size(-1)
    if not isinstance(top_k, int) or not 1 <= top_k < vocab_size:
        raise ValueError(f"top_k must be an integer in [1, {vocab_size - 1}]")
    with torch.no_grad():
        scaled = teacher_logits.float() / temperature
        values, ids = torch.topk(scaled, k=top_k, dim=-1)
        log_probs = values - torch.logsumexp(scaled, dim=-1, keepdim=True)
        probs = log_probs.exp()
        tail = (1.0 - probs.sum(dim=-1)).clamp_min(1e-8)
    return ids, log_probs, tail


def distillation_topk_kl_from_targets(student_logits, teacher_targets, temperature=2.0, mask=None):
    """KL approximation from compressed teacher top-k targets and an aggregate tail."""
    ids, teacher_log_probs, teacher_tail = teacher_targets
    if student_logits.ndim != 3 or ids.shape != teacher_log_probs.shape:
        raise ValueError("invalid student logits or compressed teacher target shapes")
    if ids.shape[:2] != student_logits.shape[:2] or ids.device != student_logits.device:
        raise ValueError("teacher targets must match student batch/sequence and device")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    selected_log_probs = student_log_probs.gather(-1, ids)
    teacher_probs = teacher_log_probs.exp()
    student_tail = (1.0 - selected_log_probs.exp().sum(dim=-1)).clamp_min(1e-8)
    per_token = (teacher_probs * (teacher_log_probs - selected_log_probs)).sum(-1)
    per_token += teacher_tail * (teacher_tail.log() - student_tail.log())
    if mask is not None:
        if mask.shape != per_token.shape:
            raise ValueError("distillation mask must match [batch, sequence]")
        weights = mask.to(device=per_token.device, dtype=per_token.dtype)
        if not torch.any(weights > 0):
            raise ValueError("distillation mask must select at least one token")
        loss = (per_token * weights).sum() / weights.sum().clamp_min(1)
    else:
        loss = per_token.mean()
    return loss * (temperature ** 2)
