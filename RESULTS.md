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

## Not measured yet

Speed, memory and perplexity. Nothing in this repository supports a performance claim.

## Limitations so far

- One machine, two models, seven prompts per model, at most 512 tokens for logits. Positions from 512 to 8191 are untested.
- Greedy parity uses six prompts per model; random token ids are checked for logits only.
- The float64 oracle is the official code with two float32 casts removed, so it is a modified oracle.
- End-of-text does not stop generation in the greedy test, on either side.
