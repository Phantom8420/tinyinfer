# DRAFT - research code, results unreviewed.
"""Logit and greedy parity of the Rust engine on the real models.

Ground truth is the NumPy reference in float64, which matches the float64 oracle to 5.1e-6 (Phase 1). The engine is
also compared with the official float32 code, and its greedy tokens with the official `generate`.

Usage: python -m bench.engine_parity   (writes results/phase2_parity.json)
"""
import gc
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bench import parity
from bench.machine import HEADER, specs
from reference import forward as ref
from reference import oracle
from tinyinfer.download import MANIFEST, model_dir
from tinyinfer.engine import DEFAULT_THREADS, Engine

ROOT = Path(__file__).parents[1]


def git_revision():
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "engine", "python", "Cargo.toml"],
                           capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return rev + ("-dirty" if dirty else "")


def float64_truth(name, prompts):
    w, cfg = ref.load(model_dir(name))
    w64 = {k: v.astype(np.float64) for k, v in w.items()}
    del w
    out = {k: ref.forward(w64, cfg, p) for k, p in prompts.items()}
    del w64
    gc.collect()
    return out


def max_diff(engine, prompts, truth):
    return {k: float(np.abs(engine.forward(p, start=0, all_logits=True) - truth[k]).max()) for k, p in prompts.items()}


def measure(name, **settings):
    ps = parity.prompts(name)
    model = oracle.load(model_dir(name), "eager")
    official = {k: oracle.logits(model, p) for k, p in ps.items()}
    text = {k: oracle.greedy(model, ps[k], parity.GREEDY_TOKENS) for k in parity.TEXTS}
    del model
    gc.collect()
    truth = float64_truth(name, ps)
    e = Engine.load(model_dir(name), max_seq=1024, **settings)
    rows = []
    for key, p in ps.items():
        got = e.forward(p, start=0, all_logits=True)
        row = {
            "prompt": key, "tokens": len(p),
            "engine_vs_float64_max_abs_diff": float(np.abs(got - truth[key]).max()),
            "engine_vs_official_float32_max_abs_diff": float(np.abs(got - official[key]).max()),
            "official_float32_vs_float64_max_abs_diff": float(np.abs(official[key] - truth[key]).max()),
            "argmax_agreement_with_official": float((got.argmax(-1) == official[key].argmax(-1)).mean()),
        }
        if key in text:
            ids = e.greedy(p, parity.GREEDY_TOKENS)
            row |= {"greedy_tokens": len(ids), "greedy_identical": ids == text[key]}
        rows.append(row)
        print(name, row, flush=True)
    e.close()
    return rows


if __name__ == "__main__":
    result = {"_header": HEADER, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": git_revision(), "machine": specs(), "seed": parity.SEED,
              "engine": {"threads": DEFAULT_THREADS, "simd": True, "blocked": True, "fused": True, "max_chunk": 64},
              "models": {n: {"revision": MANIFEST[n]["revision"], "rows": measure(n)} for n in parity.MODELS}}
    out = ROOT / "results" / "phase2_parity.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out)
