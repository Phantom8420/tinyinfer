DRAFT - research code, results unreviewed.

# Results

## Phase 1: parity of the NumPy reference

Machine: 12th Gen Intel(R) Core(TM) i5-12500H, 12 cores / 16 threads; 16 GiB RAM at
4800 MT/s configured (modules rated 6400; SMBIOS memory type 35); Microsoft Windows 11 Home Single Language 10.0.26300;
Power Scheme GUID: 6d4a03df-2de5-40af-90a3-0d19de833ec5  (ASUS Recommended); battery status 2 (2 is mains).
Software: Python 3.14.2, numpy 2.5.1, torch 2.14.0, transformers 5.17.0, tokenizers 0.23.2.

Source: [results/phase1_parity.json](results/phase1_parity.json), measured 2026-12-01T18:20:29+00:00. The five difference columns are
maximum absolute logit differences over all positions and the whole vocabulary.

| model | prompt | tokens | float64, reference vs oracle | float32, reference vs oracle | reference float32 rounding | oracle float32 rounding | oracle SDPA vs eager | smallest greedy margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M | prose | 7 | 8.6e-07 | 1.3e-04 | 1.1e-04 | 1.9e-04 | 3.4e-05 | 0.0117 |
| SmolLM2-135M | one_token | 1 | 2.1e-13 | 8.2e-05 | 8.1e-05 | 7.0e-05 | 0.0e+00 | 0.0257 |
| SmolLM2-135M | code | 17 | 7.3e-07 | 3.6e-04 | 3.5e-04 | 6.4e-05 | 3.7e-05 | 0.0105 |
| SmolLM2-135M | numbers | 19 | 1.4e-06 | 2.5e-04 | 1.7e-04 | 2.1e-04 | 4.0e-05 | 2.11 |
| SmolLM2-135M | unicode | 15 | 1.1e-06 | 7.1e-05 | 8.0e-05 | 8.0e-05 | 6.9e-05 | 0.169 |
| SmolLM2-135M | long_prose | 349 | 5.1e-06 | 1.4e-04 | 2.1e-04 | 1.5e-04 | 1.1e-04 | 0.0558 |
| SmolLM2-135M | random_512 | 512 | 2.9e-06 | 1.5e-04 | 1.6e-04 | 1.1e-04 | 6.3e-05 | not run |
| SmolLM2-360M | prose | 7 | 7.2e-07 | 7.5e-05 | 6.1e-05 | 4.5e-05 | 2.2e-05 | 0.0187 |
| SmolLM2-360M | one_token | 1 | 1.7e-13 | 2.0e-05 | 4.2e-05 | 3.7e-05 | 0.0e+00 | 0.041 |
| SmolLM2-360M | code | 17 | 7.6e-07 | 1.1e-04 | 1.8e-04 | 1.2e-04 | 2.9e-05 | 0.0127 |
| SmolLM2-360M | numbers | 19 | 7.1e-07 | 1.0e-04 | 7.0e-05 | 4.7e-05 | 3.3e-05 | 2.91 |
| SmolLM2-360M | unicode | 15 | 1.4e-06 | 1.1e-04 | 1.3e-04 | 8.0e-05 | 4.9e-05 | 0.0082 |
| SmolLM2-360M | long_prose | 349 | 3.3e-06 | 2.2e-04 | 1.1e-04 | 1.9e-04 | 5.9e-05 | 0.0502 |
| SmolLM2-360M | random_512 | 512 | 1.9e-06 | 1.4e-04 | 2.2e-04 | 1.0e-04 | 3.3e-05 | not run |

Lowest top-1 agreement over all positions: 1.0000. Greedy runs identical to
the official `generate`: 12 of 12, 64 tokens each.

Float32 differences at or above 1e-4: 10 of 14 pairs; for the official float32 code against
the float64 oracle: 7 of 14. The tolerances in force are 1e-5 in float64
and 5e-4 in float32; [docs/parity.md](docs/parity.md) gives the reasons.

### Planted bugs

Source: [results/phase1_parity_sensitivity.json](results/phase1_parity_sensitivity.json), same machine.
SmolLM2-135M, `long_prose`, float64.

| reference variant | max absolute logit difference |
| --- | --- |
| unmodified | 5.1e-06 |
| official RoPE tables | 2.5e-13 |
| float64 RoPE tables | 3.4e-05 |
| planted: norm eps 1e-6 for 1e-5 | 1.8e-02 |
| planted: RoPE base 0.1 percent high | 9.5e-03 |
| planted: one last-layer weight 5 percent high | 3.7e-04 |
| planted: mask admits one future token | 3.5e+01 |
| planted: rotation reversed | 3.6e+01 |

## Phase 2: the Rust engine

Toolchain: rustc 1.100.1 (20ddd0171 2026-11-25), host x86_64-pc-windows-gnu, LLVM 23.1.5; rayon 1.12.0.
Same machine as Phase 1. Free RAM when each run started: parity 4946 MiB,
optimisation log 3476 MiB, thread sweep 2791 MiB (other programs
were running).

### Parity

Source: [results/phase2_parity.json](results/phase2_parity.json), measured 2026-12-04T10:44:49+00:00 at 11260a5, default
settings (8 threads, all optimisations on). Maximum absolute logit difference over all positions
and the whole vocabulary. "float64" is the NumPy reference in float64.

| model | prompt | tokens | engine vs float64 | engine vs official float32 | official float32 vs float64 |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M | prose | 7 | 2.1e-04 | 1.0e-04 | 1.9e-04 |
| SmolLM2-135M | one_token | 1 | 2.1e-04 | 2.2e-04 | 7.0e-05 |
| SmolLM2-135M | code | 17 | 7.3e-05 | 8.8e-05 | 6.4e-05 |
| SmolLM2-135M | numbers | 19 | 2.0e-04 | 3.1e-04 | 2.1e-04 |
| SmolLM2-135M | unicode | 15 | 1.2e-04 | 1.3e-04 | 8.1e-05 |
| SmolLM2-135M | long_prose | 349 | 2.4e-04 | 3.5e-04 | 1.5e-04 |
| SmolLM2-135M | random_512 | 512 | 1.2e-04 | 1.3e-04 | 1.1e-04 |
| SmolLM2-360M | prose | 7 | 7.7e-05 | 8.1e-05 | 4.5e-05 |
| SmolLM2-360M | one_token | 1 | 7.7e-05 | 8.7e-05 | 3.7e-05 |
| SmolLM2-360M | code | 17 | 3.0e-04 | 2.3e-04 | 1.2e-04 |
| SmolLM2-360M | numbers | 19 | 4.3e-05 | 5.6e-05 | 4.7e-05 |
| SmolLM2-360M | unicode | 15 | 6.9e-05 | 1.4e-04 | 8.0e-05 |
| SmolLM2-360M | long_prose | 349 | 3.2e-04 | 1.7e-04 | 1.9e-04 |
| SmolLM2-360M | random_512 | 512 | 4.0e-04 | 4.9e-04 | 1.0e-04 |

Lowest top-1 agreement with the official code: 1.0000. Greedy
runs identical to the official `generate`: 12 of 12, 64 tokens each, the
engine decoding token by token from its KV cache. Tolerance in force: 5e-4 ([docs/parity.md](docs/parity.md)).

### Optimisation log

Source: [results/phase2_optimisation_log.json](results/phase2_optimisation_log.json), 2026-12-04T10:44:07+00:00, 36564d5,
SmolLM2-360M. Each step adds one switch to the previous ([docs/engine.md](docs/engine.md)); parity is rerun at every
step over the seven parity prompts. Speed: 128-token prompt, then 64 decode steps;
1 warm-up, median of 5 runs (min to max). Page faults count soft and hard faults together.

| step | change | max abs diff vs float64 | prefill tok/s | decode tok/s | page faults |
| --- | --- | --- | --- | --- | --- |
| scalar | one scalar dot product per output, one thread, weights re-read for every prompt token | 4.74e-04 | 4.5 (4.5 to 4.6) | 3.6 (3.5 to 3.6) | 17 |
| avx2 | AVX2/FMA dot products, two 8-lane accumulators | 3.96e-04 | 16.3 (16.0 to 16.8) | 8.5 (8.4 to 9.0) | 4 |
| blocked | 16-row weight tiles reused for every prompt token; four tokens per weight-row load | 3.96e-04 | 39.9 (35.8 to 49.5) | 7.6 (6.7 to 8.1) | 3 |
| threads | 8 threads over weight tiles and attention heads | 3.96e-04 | 64.5 (62.9 to 65.2) | 16.5 (15.8 to 16.7) | 4 |
| fused_swiglu | SwiGLU computed inside the gate/up tasks instead of a serial pass | 3.96e-04 | 139.6 (132.8 to 142.2) | 19.6 (19.4 to 19.7) | 5 |

### Threads

Source: [results/phase2_threads.json](results/phase2_threads.json), 2026-12-04T10:27:52+00:00, 7d8b5af, all optimisations on,
same protocol. The default, 8, has the highest median decode speed.

| threads | prefill tok/s | decode tok/s | page faults |
| --- | --- | --- | --- |
| 1 | 45.8 (41.7 to 49.6) | 8.4 (7.6 to 8.7) | 20 |
| 2 | 72.2 (60.7 to 80.6) | 13.6 (12.7 to 14.9) | 3 |
| 4 | 104.1 (67.0 to 108.4) | 18.4 (16.5 to 18.7) | 1 |
| 6 | 103.9 (89.0 to 119.1) | 18.1 (15.9 to 20.0) | 3 |
| 8 | 130.7 (105.7 to 137.9) | 19.1 (18.5 to 19.4) | 2 |
| 12 | 155.4 (147.2 to 157.9) | 16.0 (15.6 to 16.1) | 8 |
| 16 | 152.3 (145.2 to 158.7) | 12.3 (12.2 to 12.6) | 13 |

## Not measured yet

Peak memory bandwidth, a per-stage profile, comparison with PyTorch and llama.cpp (Phase 5), quantisation (Phase 3)
and speculative decoding (Phase 4). The speeds above compare this engine only with itself.

## Limitations so far

- One machine, two models, seven prompts per model, at most 512 tokens for logits. Positions from 512 to 8191 are untested.
- Greedy parity uses six prompts per model; random token ids are checked for logits only.
- The float64 oracle is the official code with two float32 casts removed, so it is a modified oracle.
- End-of-text does not stop generation in the greedy test, on either side.
- Engine: float32 only, one sequence at a time, AVX2/FMA or a scalar fallback, Windows library path.
- Timings ran on a laptop with other programs open and no core pinning; the thread choice is specific to this CPU.
