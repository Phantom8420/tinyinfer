# DRAFT - research code, results unreviewed.
"""Logit and greedy parity of the NumPy reference against transformers.

Usage: python -m bench.parity   (writes results/phase1_parity.json)
"""
import gc
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bench.machine import HEADER, specs
from reference import forward as ref
from reference import oracle
from tinyinfer.config import Config
from tinyinfer.download import MANIFEST, model_dir
from tinyinfer.tokenizer import Tokenizer

MODELS = ["SmolLM2-135M", "SmolLM2-360M"]
GREEDY_TOKENS = 64
SEED = 0
TEXTS = {
    "prose": "The history of the steam engine begins",
    "one_token": "The",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "numbers": "1, 2, 4, 8, 16, 32,",
    "unicode": "Café naïve — 東京 αβγ:",
    "long_prose": "It was the best of times, it was the worst of times, it was the age of wisdom, "
                  "it was the age of foolishness. " * 12,
}


def prompts(name):
    tok = Tokenizer(model_dir(name))
    out = {key: tok.encode(text) for key, text in TEXTS.items()}
    # Uniform random ids: an out-of-distribution stress case for the forward pass.
    vocab = Config.load(model_dir(name)).vocab_size
    out["random_512"] = np.random.default_rng(SEED).integers(0, vocab, 512).tolist()
    return out


def measure(name):
    """Parity rows for one model. The oracle is freed before the reference is loaded, to bound memory."""
    ps = prompts(name)
    model = oracle.load(model_dir(name), "eager")
    want = {k: oracle.logits(model, p) for k, p in ps.items()}
    text = {k: oracle.greedy(model, ps[k], GREEDY_TOKENS) for k in TEXTS}
    exact = oracle.logits_float64(model, ps)
    del model
    gc.collect()
    # The official code disagrees with itself across attention backends: a lower bound on float32 noise.
    model = oracle.load(model_dir(name), "sdpa")
    noise = {k: float(np.abs(oracle.logits(model, p) - want[k]).max()) for k, p in ps.items()}
    del model
    gc.collect()

    w, cfg = ref.load(model_dir(name))
    w64 = {k: v.astype(np.float64) for k, v in w.items()}
    rows = []
    for key, p in ps.items():
        got = ref.forward(w, cfg, p)
        diff = np.abs(got - want[key])
        got64 = ref.forward(w64, cfg, p)
        assert got64.dtype == exact[key].dtype == np.float64
        row = {
            "prompt": key, "tokens": len(p), "dtype": str(got.dtype),
            "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "float64_max_abs_diff": float(np.abs(got64 - exact[key]).max()),
            "reference_float32_rounding_max": float(np.abs(got - exact[key]).max()),
            "oracle_float32_rounding_max": float(np.abs(want[key] - exact[key]).max()),
            "max_abs_logit": float(np.abs(want[key]).max()),
            "oracle_sdpa_vs_eager_max_abs_diff": noise[key],
            "argmax_agreement": float((got.argmax(-1) == want[key].argmax(-1)).mean()),
        }
        if key in text:
            ids, margin = ref.greedy(w, cfg, p, GREEDY_TOKENS)
            row |= {"greedy_tokens": len(ids), "greedy_identical": ids == text[key], "greedy_min_margin": margin}
        rows.append(row)
        print(name, row, flush=True)
    return rows


if __name__ == "__main__":
    result = {"_header": HEADER, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "machine": specs(), "seed": SEED, "prompts": TEXTS,
              "models": {n: {"revision": MANIFEST[n]["revision"], "rows": measure(n)} for n in MODELS}}
    out = Path(__file__).parents[1] / "results" / "phase1_parity.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out)
