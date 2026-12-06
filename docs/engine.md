DRAFT - research code, results unreviewed.

# The engine

Source: [engine/src](../engine/src) (Rust), front end [python/tinyinfer/engine.py](../python/tinyinfer/engine.py).
Measured numbers are in [RESULTS.md](../RESULTS.md); this page explains the design.

## Why Rust, and how it is called

The brief preferred a compiled core. On this machine Rust was the shortest route to one: Visual Studio Build
Tools 2022 is installed without `cl.exe` or a Windows SDK, and the only C++ compiler found was a 32-bit GCC 6.3.
Rust 1.100.1 was installed with rustup (installer checked against its published SHA-256) for the
`x86_64-pc-windows-gnu` host, which brings its own linker. SIMD uses `std::arch` intrinsics; threads use
rayon 1.12.0, pinned in Cargo.toml and Cargo.lock.

Python calls a C ABI through `ctypes` (`ti_create`, `ti_configure`, `ti_forward`, `ti_len`, `ti_free`), so the
Python package needs no build backend beyond setuptools. Weights are loaded by the Phase 1 safetensors reader,
shape-checked in Python (the library trusts the sizes it is given), and copied into the engine.

## Memory layout

- Every weight matrix stays row-major (out, in), as in the checkpoint. Each output element is then a dot product
  of two contiguous rows, which suits both decode (one activation row) and prefill (a few rows at a time).
- Per layer, the q, k and v rows are stacked into one (H d + 2 G d, D) matrix, so the normed input is multiplied
  once instead of three times. Gate and up rows are interleaved (gate 0, up 0, gate 1, ...) into one (2F, D)
  matrix, so the task that computes a tile of it holds both halves of each SwiGLU output.
- The embedding is stored once and reused as the unembedding (tied weights).
- All arithmetic is float32. bf16 to float32 widening is exact, so weights are not rounded.

## KV cache

Keys and values are stored as (layer, kv head, position, head_dim), float32, preallocated for `max_seq`
positions when the model is created. Keys are stored after RoPE, so a cached key is never rotated again.

Size: 2 x n_layers x n_kv_heads x head_dim x positions x 4 bytes.

| model | bytes per position | 2048 positions | 8192 positions | same model with full MHA |
|---|---|---|---|---|
| SmolLM2-360M (32 layers, 5 kv heads) | 81,920 | 160 MiB | 640 MiB | 3x (15 kv heads) |
| SmolLM2-135M (30 layers, 3 kv heads) | 46,080 | 90 MiB | 360 MiB | 3x (9 kv heads) |

`forward(tokens, start)` runs `tokens` at positions start, start+1, ... and leaves the cache holding
start + len(tokens) positions. `start` may be below the current length: later positions are simply overwritten,
which is how speculative decoding will roll back rejected tokens in Phase 4.

Prefill processes the prompt in chunks of `max_chunk` tokens (default 64); scratch buffers are sized for one
chunk. Decode is the same path with one token. Only the last token's logits are computed unless all are asked
for: the (49152, 960) unembedding is the largest matrix in the 360M model.

Nothing is allocated during `forward`: a Rust test with a counting allocator runs prefill and 29 decode steps
with zero allocations (one thread; with a thread pool, rayon's own bookkeeping was not checked).

## Attention

The causal mask is the loop bound: the query at position p reads keys 0..p only, so no -inf entries are made.
Query head i reads key/value head i / (n_heads / n_kv_heads), the same grouping as `np.repeat` in the reference.
Scores are divided by sqrt(head_dim), the softmax subtracts the row maximum, and probabilities are normalised
before the weighted sum of values, as in the reference.

## Optimisations, each a runtime switch

All of them stay in one build and are selected by `Engine.configure`, so the optimisation log is reproduced by
one command and every step is checked for parity on the same binary.

| switch | what changes | changes results? |
|---|---|---|
| `simd` | AVX2/FMA dot products with two 8-lane accumulators, against one scalar accumulator | yes: summation order |
| `blocked` | each task takes a tile of 16 weight rows (61 KB at D = 960) and multiplies every prompt token by it while it is in cache; with `simd`, one load of a weight row serves four tokens | no |
| `threads` | tiles of weight rows, and attention heads, are spread over a rayon pool | no |
| `fused` | SwiGLU is computed inside the gate/up tasks instead of in a serial pass afterwards | no |

"No" is tested bit for bit: every output element is the same dot product in the same order whichever way the
work is grouped, and the four-token kernel repeats the one-token kernel's steps exactly. So cached decode equals a
full recompute exactly, and so do grouped-query attention and multi-head attention with repeated keys and values.

Fusion that was done because it measured worthwhile: SwiGLU. On this toolchain `f32::exp` (MinGW `expf`) takes
about 34 ns, so a serial SwiGLU pass over 64 x 2560 x 32 elements costs about 180 ms per 64-token chunk of the
360M model and capped thread scaling. RoPE is applied to the keys as they are written into the cache (one pass).
RMSNorm was not fused into the following matrix product: it reads D values per token, which is small next to
the D x (H d + 2 G d) weights that follow it.

## Threads

One thread count serves prefill and decode. It was chosen from a sweep over 1, 2, 4, 6, 8, 12 and 16 threads by
the highest median decode speed (results/phase2_threads.json). The i5-12500H has 4 performance cores with two
threads each and 8 efficiency cores; the sweep is not pinned to either kind. A first sweep run was discarded
without being saved: its timings jumped between thread counts while the machine had about 2 GB of RAM free, and
the benchmark had no paging counter yet. It now records the page faults of each timed configuration.

## Known limits

- x86-64 with AVX2 and FMA for the fast path; other CPUs fall back to the scalar kernel (only the scalar path is
  tested there by construction, not on real hardware).
- `max_seq` defaults to 2048 positions, not the model's 8192, to keep the cache at 160 MiB.
- The library path is a Windows `.dll` under `target/release`.
- One sequence at a time: no batching of independent requests.
