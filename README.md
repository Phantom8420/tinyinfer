DRAFT - research code, results unreviewed.

# tinyinfer

A CPU inference engine for small Llama-architecture language models, built from first principles.
**Status: Phase 2 of 6.** A NumPy reference forward pass with parity tests (Phase 1), and a Rust engine with a
KV cache, AVX2 kernels and threads that matches it (Phase 2). Speeds so far compare the engine only with itself.

## Install (Windows, Python 3.14)

```powershell
python -m pip install -e .[test]
cargo build --release
python -m tinyinfer.download
python -m pytest -rs
```

The download is about 1 GB from Hugging Face, checked against pinned SHA-256 sums. The models are SmolLM2-360M and
SmolLM2-135M, Apache-2.0 according to their model cards. They are stored in `%LOCALAPPDATA%\tinyinfer\models`
(set `TINYINFER_MODELS` to move them), never in this repository. `cargo` comes from rustup (Rust 1.100.1, host
`x86_64-pc-windows-gnu`); `cargo test --release` runs the Rust tests. The 100 Python tests took about 17 minutes on the
machine in RESULTS.md, mostly because the reference's greedy parity recomputes the full sequence for every token. `make` targets exist but `make` is
not required.

## Layout

| path | contents |
|---|---|
| `engine/` | Rust engine: kernels, forward pass with KV cache, C ABI; `Cargo.toml` is at the root |
| `python/tinyinfer/` | safetensors loader, config, tokenizer glue, downloader with checksums, engine front end |
| `reference/` | NumPy forward pass; `oracle.py` wraps the official implementation |
| `bench/` | parity measurement, planted-bug sensitivity, report writer, machine specs |
| `tests/`, `docs/`, `results/` | tests, derivations, measured data |

`python/tinyinfer` depends only on NumPy and `tokenizers`; BPE is not reimplemented. `torch`, `transformers` and
`safetensors` are used only by tests and the oracle.

| result | command | file |
|---|---|---|
| parity data | `python -m bench.parity` | `results/phase1_parity.json` |
| planted-bug data | `python -m bench.parity_sensitivity` | `results/phase1_parity_sensitivity.json` |
| engine parity | `python -m bench.engine_parity` | `results/phase2_parity.json` |
| optimisation log | `python -m bench.engine_speed steps` | `results/phase2_optimisation_log.json` |
| thread sweep | `python -m bench.engine_speed threads` | `results/phase2_threads.json` |
| tables in RESULTS.md | `python -m bench.report` | `RESULTS.md` |

Docs: [models](docs/models.md), [forward pass and RoPE](docs/forward_pass.md), [parity](docs/parity.md),
[engine, KV cache and optimisations](docs/engine.md).

## Related work

Titles and first authors were checked on arxiv.org.

- Vaswani et al., "Attention Is All You Need", [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
- Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models", [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Zhang et al., "Root Mean Square Layer Normalization", [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- Shazeer, "GLU Variants Improve Transformer", [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding", [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling", [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
- Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- llama.cpp, [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
