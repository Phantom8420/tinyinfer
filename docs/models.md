DRAFT - research code, results unreviewed.

# Model record

Read from the Hugging Face Hub on 2026-12-01. Revisions, sizes and SHA-256 sums are pinned in
[models.json](../python/tinyinfer/models.json) and checked by `python -m tinyinfer.download`.

| | target | draft |
|---|---|---|
| repository | [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) |
| revision | f8027fd0eaeea54caa13c31d31b9fdc459c38b49 | 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 |
| parameters (Hub metadata) | 361,821,120 | 134,515,008 |
| weight file | 723,674,912 bytes, bf16 | 269,060,552 bytes, bf16 |
| architecture | LlamaForCausalLM, grouped-query | LlamaForCausalLM, grouped-query |
| licence (model card) | Apache-2.0 | Apache-2.0 |
| gated | no | no |
| language | English | English |
| pretraining tokens (model card) | 4 trillion | 2 trillion |

Paper: Ben Allal et al., "SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model",
[arXiv:2502.02737](https://arxiv.org/abs/2502.02737).

Both are base (not instruction-tuned) models. The card warns that output may be inaccurate or biased.
The `tokenizer.json` files are byte-identical (same SHA-256), which speculative decoding needs.

## Why these

- Plain Llama blocks: no biases, no RoPE scaling, no query/key norms, no mixture of experts.
- Grouped-query attention is real here (15:5 and 9:3 heads), not only a test configuration.
- Apache-2.0 and ungated, so the download is reproducible without an account.

Known weakness: the draft has 0.37 of the target's parameters, so its cost ratio c is high for speculative decoding.
A speedup may be small or absent; Phase 4 measures it.

## Licence notes

The repository holds no weights. Weights go to `%LOCALAPPDATA%\tinyinfer\models`, or to `TINYINFER_MODELS` if set.
The licence was read from the model card metadata; it has not been independently verified.
