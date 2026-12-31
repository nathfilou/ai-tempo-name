"""FilouLM: compact decoder-only Transformer research implementation.

Features: RoPE, native grouped-query SDPA, RMSNorm, SwiGLU, optional tied
embeddings, gradient-checkpoint-ready blocks, and incremental KV-cache decoding.
No pretrained weights are included.
"""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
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
        if min(self.max_seq_len, self.dim, self.n_layers, self.n_heads, self.n_kv_heads) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.dim // self.n_heads) % 2:
            raise ValueError("head dimension must be even for RoPE")
        if self.multiple_of <= 0:
            raise ValueError("multiple_of must be positive")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Keep variance accumulation in FP32 for stable mixed-precision training.
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * norm.to(x.dtype)) * self.weight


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

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if past_key_value is not None:
            old_k, old_v = past_key_value
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        present = (k, v) if use_cache else None

        # Native GQA avoids explicitly repeating K/V heads on supported PyTorch backends.
        # Cached decoding has a single query against all previous keys, so no causal mask
        # is needed: every supplied key is from the past or current position.
        kwargs = {"dropout_p": self.dropout if self.training else 0.0}
        if past_key_value is None:
            kwargs["is_causal"] = True
        else:
            kwargs["is_causal"] = False
        if self.n_heads != self.n_kv_heads:
            kwargs["enable_gqa"] = True
        try:
            y = F.scaled_dot_product_attention(q, k, v, **kwargs)
        except TypeError:
            # Compatibility fallback for older PyTorch versions lacking enable_gqa.
            kwargs.pop("enable_gqa", None)
            if self.n_heads != self.n_kv_heads:
                repeat = self.n_heads // self.n_kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, **kwargs)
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
                self.attn_norm(x), cos, sin, past_key_value=past_key_value, use_cache=True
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

        # Initialize modules before tying weights: otherwise the shared matrix is
        # accidentally initialized twice (once as Embedding and once as Linear).
        self.apply(self._init_weights)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0,
                            std=0.02 / (2 * cfg.n_layers) ** 0.5)
            nn.init.normal_(layer.ffn.down.weight, mean=0.0,
                            std=0.02 / (2 * cfg.n_layers) ** 0.5)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        head_dim = cfg.dim // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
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
        _, seq = input_ids.shape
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
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        if use_cache:
            return logits, loss, tuple(presents)
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=0.8, top_k=50):
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        self.eval()
        input_ids = input_ids[:, -self.config.max_seq_len:]
        logits, _, cache = self(input_ids, use_cache=True)
        for step in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k and top_k > 0:
                    k = min(int(top_k), next_logits.size(-1))
                    threshold = torch.topk(next_logits, k, dim=-1).values[:, -1, None]
                    next_logits = next_logits.masked_fill(next_logits < threshold, -float("inf"))
                next_id = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if step + 1 < max_new_tokens:
                if input_ids.size(1) >= self.config.max_seq_len:
                    input_ids = input_ids[:, -self.config.max_seq_len:]
                    logits, _, cache = self(input_ids, use_cache=True)
                else:
                    logits, _, cache = self(next_id, past_key_values=cache, use_cache=True)
        return input_ids

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
