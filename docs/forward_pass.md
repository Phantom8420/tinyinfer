DRAFT - research code, results unreviewed.

# Forward pass

Implemented in [reference/forward.py](../reference/forward.py). Symbols: T tokens, V vocabulary,
D model width, L layers, H query heads, G key/value heads, d = D / H, F feed-forward width.

| | V | D | L | H | G | d | F | RoPE base | norm eps | max T |
|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M (target) | 49152 | 960 | 32 | 15 | 5 | 64 | 2560 | 100000 | 1e-5 | 8192 |
| SmolLM2-135M (draft) | 49152 | 576 | 30 | 9 | 3 | 64 | 1536 | 100000 | 1e-5 | 8192 |

Values come from each model's `config.json` at the pinned revision. Embeddings are tied, there are no biases,
and both models share three query heads per key/value head. Matrices multiply row vectors below; the file stores
the transpose of each (PyTorch's `Linear` weight is out x in).

| step | formula | output shape |
|---|---|---|
| embed | `x = E[tokens]` | (T, D) |
| attention norm | `h = RMSNorm(x)` | (T, D) |
| queries | `Q = rope(h W_q)` | (H, T, d) |
| keys, values | `K = rope(h W_k)`, `V = h W_v` | (G, T, d) |
| share keys, values | head i uses group floor(i G / H) | (H, T, d) |
| scores | `A = softmax(Q K^T / sqrt(d) + mask)` | (H, T, T) |
| attention output | `x = x + concat_heads(A V) W_o` | (T, D) |
| feed-forward | `h = RMSNorm(x)`, `x = x + (silu(h W_gate) * (h W_up)) W_down` | (T, D) |
| final norm, unembed | `logits = RMSNorm(x) E^T` | (T, V) |

`RMSNorm(x) = g * x / sqrt(mean(x^2) + eps)`, with a learned g of length D. `silu(z) = z / (1 + e^-z)`.
`mask` is 0 for column <= row and -inf otherwise.

## RoPE as this model uses it

For i = 0 .. d/2 - 1 and position t:

    w_i = theta^(-2i/d),  theta = 100000
    x'[i]       = x[i] cos(t w_i) - x[i + d/2] sin(t w_i)
    x'[i + d/2] = x[i + d/2] cos(t w_i) + x[i] sin(t w_i)

It is applied to queries and keys, never to values. Two details decide parity:

- Pairing is (i, i + d/2), the Hugging Face weight layout. The RoFormer paper writes (2i, 2i + 1); using that pairing
  on these weights gives wrong logits.
- Angles are computed in float32, as the official code does. Float64 angles would change the logits (see parity.md).

Each pair is rotated by an angle linear in t, so it keeps its length and `rope(q, s) . rope(k, t)` depends only on s - t.
Both properties are tested in [tests/test_forward.py](../tests/test_forward.py).

## Weights

Stored as bf16. Widening to float32 is exact (bf16 is the upper 16 bits of an f32), so float32 inference introduces
no rounding of the weights. All arithmetic after that is float32.
