DRAFT - research code, results unreviewed.

# For a human to do

- [ ] Verify the model licence. Apache-2.0 comes from the model card metadata; the model repositories hold no LICENSE file.
- [ ] Choose a licence for this repository.
- [ ] Review the parity criterion in docs/parity.md, in particular float32 at 5e-4 instead of the 1e-4 example.
- [ ] Isolate why float32 rounding on 135M `code` is five times the official code's.
- [ ] Run the parity tests on another CPU.
- [ ] Try a larger model.
- [ ] Add continuous batching or a paged KV cache.
- [ ] Review the kernels for correctness on other CPUs: only AVX2/FMA and the scalar fallback exist, tested on one CPU.
- [ ] Review the `unsafe` blocks in engine/src/model.rs (shared output pointer across threads).
- [ ] Repeat the timings with other programs closed, and with threads pinned to performance cores.
- [ ] Decide whether 5e-4 is still the right float32 tolerance: the engine reaches 4.9e-4 against the official
      float32 code (360M, `random_512`), and the scalar kernel 4.7e-4 against float64.
- [ ] Explain why decode at the `blocked` step measured slower than at `avx2` (7.6 against 8.5 tok/s); blocking
      should not change single-token work.
- [ ] Rewrite the prose in your own words.
