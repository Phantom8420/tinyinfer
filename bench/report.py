# DRAFT - research code, results unreviewed.
"""Write RESULTS.md from results/*.json.  Usage: python -m bench.report"""
import json
from pathlib import Path

from bench.machine import HEADER

ROOT = Path(__file__).parents[1]
COLUMNS = {
    "float64, reference vs oracle": "float64_max_abs_diff",
    "float32, reference vs oracle": "max_abs_diff",
    "reference float32 rounding": "reference_float32_rounding_max",
    "oracle float32 rounding": "oracle_float32_rounding_max",
    "oracle SDPA vs eager": "oracle_sdpa_vs_eager_max_abs_diff",
}


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def phase2():
    par, log, th = load("phase2_parity.json"), load("phase2_optimisation_log.json"), load("phase2_threads.json")
    m = log["machine"]
    rows = [(n, r) for n, x in par["models"].items() for r in x["rows"]]
    text = [r for _, r in rows if "greedy_identical" in r]

    def fmt(x):
        return f"{x['median']:.1f} ({x['min']:.1f} to {x['max']:.1f})"

    parity = table(["model", "prompt", "tokens", "engine vs float64", "engine vs official float32",
                    "official float32 vs float64"],
                   [[n, r["prompt"], r["tokens"], *(f"{r[c]:.1e}" for c in (
                       "engine_vs_float64_max_abs_diff", "engine_vs_official_float32_max_abs_diff",
                       "official_float32_vs_float64_max_abs_diff"))] for n, r in rows])
    steps = table(["step", "change", "max abs diff vs float64", "prefill tok/s", "decode tok/s", "page faults"],
                  [[r["step"], r["change"], f"{r['max_abs_diff_vs_float64']:.2e}", fmt(r["prefill_tokens_per_s"]),
                    fmt(r["decode_tokens_per_s"]), r["page_faults_timed"]] for r in log["steps"]])
    threads = table(["threads", "prefill tok/s", "decode tok/s", "page faults"],
                    [[r["threads"], fmt(r["prefill_tokens_per_s"]), fmt(r["decode_tokens_per_s"]),
                      r["page_faults_timed"]] for r in th["rows"]])
    p = log["protocol"]
    return f"""## Phase 2: the Rust engine

Toolchain: {m['rustc'][0]}, host {m['rustc'][4].split()[-1]}, LLVM {m['rustc'][-1].split()[-1]}; rayon 1.12.0.
Same machine as Phase 1. Free RAM when each run started: parity {par['machine']['ram_free_kib'] >> 10} MiB,
optimisation log {m['ram_free_kib'] >> 10} MiB, thread sweep {th['machine']['ram_free_kib'] >> 10} MiB (other programs
were running).

### Parity

Source: [results/phase2_parity.json](results/phase2_parity.json), measured {par['utc']} at {par['git'][:7]}, default
settings ({par['engine']['threads']} threads, all optimisations on). Maximum absolute logit difference over all positions
and the whole vocabulary. "float64" is the NumPy reference in float64.

{parity}

Lowest top-1 agreement with the official code: {min(r['argmax_agreement_with_official'] for _, r in rows):.4f}. Greedy
runs identical to the official `generate`: {sum(r['greedy_identical'] for r in text)} of {len(text)}, 64 tokens each, the
engine decoding token by token from its KV cache. Tolerance in force: 5e-4 ([docs/parity.md](docs/parity.md)).

### Optimisation log

Source: [results/phase2_optimisation_log.json](results/phase2_optimisation_log.json), {log['utc']}, {log['git'][:7]},
{log['model']}. Each step adds one switch to the previous ([docs/engine.md](docs/engine.md)); parity is rerun at every
step over the seven parity prompts. Speed: {p['prompt_tokens']}-token prompt, then {p['decode_tokens']} decode steps;
{p['warmup']} warm-up, median of {p['runs']} runs (min to max). Page faults count soft and hard faults together.

{steps}

### Threads

Source: [results/phase2_threads.json](results/phase2_threads.json), {th['utc']}, {th['git'][:7]}, all optimisations on,
same protocol. The default, 8, has the highest median decode speed.

{threads}

"""


def main():
    d, s = load("phase1_parity.json"), load("phase1_parity_sensitivity.json")
    m = d["machine"]
    rows = [(name, r) for name, x in d["models"].items() for r in x["rows"]]
    text = [r for _, r in rows if "greedy_identical" in r]
    over = {c: sum(r[c] >= 1e-4 for _, r in rows) for c in ("max_abs_diff", "oracle_float32_rounding_max")}
    parity = table(
        ["model", "prompt", "tokens", *COLUMNS, "smallest greedy margin"],
        [[n, r["prompt"], r["tokens"], *(f"{r[c]:.1e}" for c in COLUMNS.values()),
          f"{r['greedy_min_margin']:.3g}" if "greedy_min_margin" in r else "not run"] for n, r in rows],
    )
    planted = table(["reference variant", "max absolute logit difference"],
                    [[k, f"{v:.1e}"] for k, v in s["float64_max_abs_logit_diff"].items()])
    packages = ", ".join(f"{k} {v}" for k, v in m["packages"].items())
    (ROOT / "RESULTS.md").write_text(f"""{HEADER}

# Results

## Phase 1: parity of the NumPy reference

Machine: {m['cpu']}, {m['cores']} cores / {m['threads']} threads; {m['ram_bytes'] >> 30} GiB RAM at
{m['ram_configured_mts']} MT/s configured (modules rated {m['ram_rated_mts']}; SMBIOS memory type {m['ram_smbios_type']}); {m['os']};
{m['power_scheme']}; battery status {m['battery_status']} (2 is mains).
Software: Python {m['python']}, {packages}.

Source: [results/phase1_parity.json](results/phase1_parity.json), measured {d['utc']}. The five difference columns are
maximum absolute logit differences over all positions and the whole vocabulary.

{parity}

Lowest top-1 agreement over all positions: {min(r['argmax_agreement'] for _, r in rows):.4f}. Greedy runs identical to
the official `generate`: {sum(r['greedy_identical'] for r in text)} of {len(text)}, 64 tokens each.

Float32 differences at or above 1e-4: {over['max_abs_diff']} of {len(rows)} pairs; for the official float32 code against
the float64 oracle: {over['oracle_float32_rounding_max']} of {len(rows)}. The tolerances in force are 1e-5 in float64
and 5e-4 in float32; [docs/parity.md](docs/parity.md) gives the reasons.

### Planted bugs

Source: [results/phase1_parity_sensitivity.json](results/phase1_parity_sensitivity.json), same machine.
{s['model']}, `{s['prompt']}`, float64.

{planted}

{phase2()}## Not measured yet

Peak memory bandwidth, a per-stage profile, comparison with PyTorch and llama.cpp (Phase 5), quantisation (Phase 3)
and speculative decoding (Phase 4). The speeds above compare this engine only with itself.

## Limitations so far

- One machine, two models, seven prompts per model, at most 512 tokens for logits. Positions from 512 to 8191 are untested.
- Greedy parity uses six prompts per model; random token ids are checked for logits only.
- The float64 oracle is the official code with two float32 casts removed, so it is a modified oracle.
- End-of-text does not stop generation in the greedy test, on either side.
- Engine: float32 only, one sequence at a time, AVX2/FMA or a scalar fallback, Windows library path.
- Timings ran on a laptop with other programs open and no core pinning; the thread choice is specific to this CPU.
""", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
