# DRAFT - research code, results unreviewed.
"""Plain NumPy reference forward pass for Llama-architecture models.

No cache, no batching, no threads of its own: every call recomputes the whole sequence.
Shapes: T tokens, D d_model, H query heads, G key/value heads, d = D / H, F d_ff, V vocab.
"""
import numpy as np

from tinyinfer.config import Config
from tinyinfer.safetensors import load_float32


def rms_norm(x, weight, eps):  # (T, D), (D,) -> (T, D)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def rope_tables(T, d, theta):  # -> cos, sin: (T, d/2)
    # float32 throughout, as in the official code: float64 angles would differ from the oracle's.
    inv_freq = np.float32(1) / np.float32(theta) ** (np.arange(0, d, 2, dtype=np.float32) / np.float32(d))
    angle = np.arange(T, dtype=np.float32)[:, None] * inv_freq
    return np.cos(angle), np.sin(angle)


def apply_rope(x, cos, sin):  # (H, T, d) -> (H, T, d)
    # Dimension i pairs with i + d/2 (Hugging Face weight layout), not with i + 1.
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(x, w, prefix, cfg, cos, sin):  # (T, D) -> (T, D)
    T, d = x.shape[0], cfg.head_dim

    def heads(name, n):  # (T, D) @ (D, n*d) -> (n, T, d)
        return (x @ w[f"{prefix}.{name}.weight"].T).reshape(T, n, d).transpose(1, 0, 2)

    q = apply_rope(heads("q_proj", cfg.n_heads), cos, sin)     # (H, T, d)
    k = apply_rope(heads("k_proj", cfg.n_kv_heads), cos, sin)  # (G, T, d)
    v = heads("v_proj", cfg.n_kv_heads)                        # (G, T, d)
    group = cfg.n_heads // cfg.n_kv_heads
    k, v = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)  # (H, T, d)

    scores = q @ k.transpose(0, 2, 1) / d**0.5  # (H, T, T)
    scores[:, np.triu(np.ones((T, T), bool), k=1)] = -np.inf         # position t sees only <= t
    out = softmax(scores) @ v                                        # (H, T, d)
    return out.transpose(1, 0, 2).reshape(T, -1) @ w[f"{prefix}.o_proj.weight"].T


def mlp(x, w, prefix):  # SwiGLU: (T, D) -> (T, F) -> (T, D)
    g = x @ w[f"{prefix}.gate_proj.weight"].T
    silu = g / (1 + np.exp(-g))
    return (silu * (x @ w[f"{prefix}.up_proj.weight"].T)) @ w[f"{prefix}.down_proj.weight"].T


def forward(w, cfg, tokens):  # T ids -> logits (T, V)
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or not 0 < tokens.size <= cfg.max_seq:
        raise ValueError("expected 1 to max_seq tokens in one dimension")
    if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
        raise ValueError("token id out of range")
    cos, sin = rope_tables(tokens.size, cfg.head_dim, cfg.rope_theta)
    x = w["model.embed_tokens.weight"][tokens]  # (T, D)
    for i in range(cfg.n_layers):
        p = f"model.layers.{i}"
        h = rms_norm(x, w[f"{p}.input_layernorm.weight"], cfg.norm_eps)
        x = x + attention(h, w, f"{p}.self_attn", cfg, cos, sin)
        h = rms_norm(x, w[f"{p}.post_attention_layernorm.weight"], cfg.norm_eps)
        x = x + mlp(h, w, f"{p}.mlp")
    x = rms_norm(x, w["model.norm.weight"], cfg.norm_eps)
    unembed = w["model.embed_tokens.weight" if cfg.tied else "lm_head.weight"]  # (V, D)
    return x @ unembed.T


def greedy(w, cfg, tokens, n, eos=None):
    """Return (generated ids, smallest top-1 minus top-2 logit margin seen)."""
    tokens, out, margin = list(tokens), [], np.inf
    for _ in range(n):
        logits = forward(w, cfg, tokens)[-1]
        second, first = np.partition(logits, -2)[-2:]
        margin = min(margin, float(first - second))
        out.append(int(logits.argmax()))
        tokens.append(out[-1])
        if out[-1] == eos:
            break
    return out, margin


def load(model_dir):
    cfg = Config.load(model_dir)
    return load_float32(model_dir / "model.safetensors"), cfg
