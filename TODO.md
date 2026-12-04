DRAFT - research code, results unreviewed.

# For a human to do

- [ ] Verify the model licence. Apache-2.0 comes from the model card metadata; the model repositories hold no LICENSE file.
- [ ] Choose a licence for this repository.
- [ ] Review the parity criterion in docs/parity.md, in particular float32 at 5e-4 instead of the 1e-4 example.
- [ ] Isolate why float32 rounding on 135M `code` is five times the official code's.
- [ ] Run the parity tests on another CPU.
- [ ] Try a larger model.
- [ ] Add continuous batching or a paged KV cache.
- [ ] Review the kernels for correctness on other CPUs (from Phase 2).
- [ ] Rewrite the prose in your own words.
