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

## Not measured yet

Speed, memory and perplexity. Nothing in this repository supports a performance claim.

## Limitations so far

- One machine, two models, seven prompts per model, at most 512 tokens for logits. Positions from 512 to 8191 are untested.
- Greedy parity uses six prompts per model; random token ids are checked for logits only.
- The float64 oracle is the official code with two float32 casts removed, so it is a modified oracle.
- End-of-text does not stop generation in the greedy test, on either side.
""", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
