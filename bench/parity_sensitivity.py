# DRAFT - research code, results unreviewed.
"""How far the float64 parity check moves when a bug is planted in the reference.

Usage: python -m bench.parity_sensitivity   (writes results/phase1_parity_sensitivity.json)
"""
import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bench.machine import HEADER, specs
from bench.parity import prompts
from reference import forward as ref
from reference import oracle
from tinyinfer.download import model_dir

MODEL, PROMPT = "SmolLM2-135M", "long_prose"


def main():
    p = prompts(MODEL)[PROMPT]
    model = oracle.load(model_dir(MODEL))
    cos, sin = model.model.rotary_emb(torch.zeros(1, dtype=torch.float32), torch.arange(len(p))[None])
    half = model.config.hidden_size // model.config.num_attention_heads // 2
    hf_tables = cos[0, :, :half].numpy(), sin[0, :, :half].numpy()
    want = oracle.logits_float64(model, {PROMPT: p})[PROMPT]
    w, cfg = ref.load(model_dir(MODEL))
    w = {k: v.astype(np.float64) for k, v in w.items()}

    def diff(w=w, cfg=cfg):
        return float(np.abs(ref.forward(w, cfg, p) - want).max())

    def float64_tables(T, d, theta):
        angle = np.arange(T)[:, None] * float(theta) ** (-np.arange(0, d, 2) / d)
        return np.cos(angle), np.sin(angle)

    triu, apply_rope = np.triu, ref.apply_rope
    key = "model.layers.29.mlp.up_proj.weight"
    scaled = w[key].copy()
    scaled[0, 0] *= 1.05
    out = {"unmodified": diff()}
    with patch.object(ref, "rope_tables", lambda *a: hf_tables):
        out["official RoPE tables"] = diff()
    with patch.object(ref, "rope_tables", float64_tables):
        out["float64 RoPE tables"] = diff()
    out["planted: norm eps 1e-6 for 1e-5"] = diff(cfg=dataclasses.replace(cfg, norm_eps=1e-6))
    out["planted: RoPE base 0.1 percent high"] = diff(cfg=dataclasses.replace(cfg, rope_theta=cfg.rope_theta * 1.001))
    out["planted: one last-layer weight 5 percent high"] = diff(w=w | {key: scaled})
    with patch.object(np, "triu", lambda x, k: triu(x, k + 1)):
        out["planted: mask admits one future token"] = diff()
    with patch.object(ref, "apply_rope", lambda x, c, s: apply_rope(x, c, -s)):
        out["planted: rotation reversed"] = diff()
    return out


if __name__ == "__main__":
    result = {"_header": HEADER, "machine": specs(), "model": MODEL, "prompt": PROMPT,
              "float64_max_abs_logit_diff": main()}
    print(json.dumps(result, indent=2))
    path = Path(__file__).parents[1] / "results" / "phase1_parity_sensitivity.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
