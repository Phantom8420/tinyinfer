DRAFT - research code, results unreviewed.

# Parity criterion

The oracle is `transformers` 5.17.0 `LlamaForCausalLM`, eager attention, float32, on the same weights.

The first criterion was the example tolerance in the brief: max absolute logit difference below 1e-4 in float32.
**It failed on 10 of 14 model and prompt pairs (worst 3.6e-4).** Work stopped there to find the cause.

## What was found

1. **The algorithm is the same.** With both sides in float64 the worst difference is 5.1e-6, and below 1e-12 for a
   one-token prompt. The official code casts to float32 in RMSNorm and softmax even in float64 mode; the oracle
   removes those two casts for this comparison.
2. **The remaining 5.1e-6 is one known cause.** RoPE tables are float32 on both sides, and NumPy's and PyTorch's float32
   tables differ in the last place. Feeding the official tables to the reference lowers the difference from 5.1e-6 to
   2.5e-13 on the 135M model, `long_prose` prompt.
3. **The float32 gap is rounding.** Against the float64 oracle, the reference is off by up to 3.5e-4 and the official
   float32 code by up to 2.1e-4. The official code exceeds 1e-4 on 7 of 14 pairs, so even an exact implementation
   would fail a 1e-4 float32 check against it there.
4. **Float64 parity catches planted bugs.** Every bug tried moves the difference by at least 70 times: wrong norm
   epsilon, RoPE base off by 0.1 percent, one last-layer weight off by 5 percent, a leaky mask, reversed rotation.

## Criterion in force

| check | tolerance | role |
|---|---|---|
| float64 logits against float64 oracle | 1e-5 | the algorithm is right |
| float32 logits against float32 oracle | 5e-4 | rounding stays in the expected range |
| 64 greedy tokens against official `generate` | identical | end to end |

5e-4 is a judgement: 1.4 times the worst value seen. Float32 parity alone would not catch a one-weight error of the
size above (3.7e-4), which is why the float64 check exists. The smallest top-1 to top-2 margin in any greedy run was
0.0082, 16 times the float32 tolerance, so token agreement was not luck on these prompts.

One pair stands out: on 135M `code` the reference's rounding error (3.5e-4) is about five times the official code's
(6.4e-5). The float64 check passes there (7.3e-7), so it is rounding, but the operation responsible was not isolated.

Data: [phase1_parity.json](../results/phase1_parity.json),
[phase1_parity_sensitivity.json](../results/phase1_parity_sensitivity.json).
