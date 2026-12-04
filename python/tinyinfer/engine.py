# DRAFT - research code, results unreviewed.
"""Python front end for the Rust engine in engine/src, loaded through ctypes.

Build the library first: `cargo build --release`. Set TINYINFER_ENGINE to use a library somewhere else.
"""
import ctypes
import os
from pathlib import Path

import numpy as np

from tinyinfer.config import Config
from tinyinfer.safetensors import load_float32

# shortcut: finds the library in the source tree only, which suits an editable install; package it for a wheel.
LIB_PATH = Path(os.environ.get(
    "TINYINFER_ENGINE", Path(__file__).resolve().parents[2] / "target" / "release" / "tinyinfer_engine.dll"))
# Chosen from the thread sweep in results/phase2_threads.json (docs/engine.md).
DEFAULT_THREADS = 8
ERRORS = {1: "start beyond cache or past max_seq", 2: "token id out of range", 3: "output size", 4: "bad config"}
LAYER_WEIGHTS = ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

_lib = None


def lib():
    global _lib
    if _lib is None:
        if not LIB_PATH.exists():
            raise FileNotFoundError(f"{LIB_PATH} not found; run: cargo build --release")
        _lib = ctypes.CDLL(str(LIB_PATH))
        p, size = ctypes.c_void_p, ctypes.c_size_t
        _lib.ti_create.argtypes = [p, ctypes.c_float, p, p, p, p, p, p]
        _lib.ti_create.restype = p
        _lib.ti_configure.argtypes = [p, size, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool]
        _lib.ti_forward.argtypes = [p, p, size, size, p, ctypes.c_bool]
        _lib.ti_len.argtypes = [p]
        _lib.ti_len.restype = size
        _lib.ti_free.argtypes = [p]
    return _lib


def rope_tables(T, d, theta):  # -> cos, sin: (T, d/2)
    # Same float32 computation as reference.forward.rope_tables (tests check they are equal).
    inv_freq = np.float32(1) / np.float32(theta) ** (np.arange(0, d, 2, dtype=np.float32) / np.float32(d))
    angle = np.arange(T, dtype=np.float32)[:, None] * inv_freq
    return np.cos(angle), np.sin(angle)


def expected_shapes(cfg):
    D, F, q, kv = cfg.d_model, cfg.d_ff, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    shapes = {"model.embed_tokens.weight": (cfg.vocab_size, D), "model.norm.weight": (D,)}
    if not cfg.tied:
        shapes["lm_head.weight"] = (cfg.vocab_size, D)
    per_layer = [(D,), (q, D), (kv, D), (kv, D), (D, q), (D,), (F, D), (F, D), (D, F)]
    for i in range(cfg.n_layers):
        shapes.update({f"model.layers.{i}.{n}.weight": s for n, s in zip(LAYER_WEIGHTS, per_layer)})
    return shapes


class Engine:
    """One model with its KV cache. `forward` appends to the cache unless `start` rewinds it."""

    _m = None

    def __init__(self, weights, cfg, max_seq=2048, max_chunk=64, threads=DEFAULT_THREADS, simd=True, blocked=True,
                 fused=True):
        if not 0 < max_seq <= cfg.max_seq or max_chunk < 1:
            raise ValueError("need 0 < max_seq <= cfg.max_seq and max_chunk >= 1")
        # The library trusts these sizes, so check every shape here.
        arrays = {}
        for name, shape in expected_shapes(cfg).items():
            if weights[name].shape != shape:
                raise ValueError(f"{name}: shape {weights[name].shape}, expected {shape}")
            arrays[name] = np.ascontiguousarray(weights[name], np.float32)
        cos, sin = (np.ascontiguousarray(a) for a in rope_tables(max_seq, cfg.head_dim, cfg.rope_theta))
        layers = [arrays[f"model.layers.{i}.{n}.weight"].ctypes.data for i in range(cfg.n_layers) for n in LAYER_WEIGHTS]
        dims = (ctypes.c_size_t * 8)(cfg.vocab_size, cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.n_heads,
                                     cfg.n_kv_heads, max_seq, max_chunk)
        self.cfg, self.max_seq = cfg, max_seq
        self._m = lib().ti_create(
            dims, cfg.norm_eps, arrays["model.embed_tokens.weight"].ctypes.data,
            None if cfg.tied else arrays["lm_head.weight"].ctypes.data, arrays["model.norm.weight"].ctypes.data,
            (ctypes.c_void_p * len(layers))(*layers), cos.ctypes.data, sin.ctypes.data)
        if not self._m:
            raise ValueError("engine rejected the model dimensions")
        self.configure(threads, simd, blocked, fused)

    @classmethod
    def load(cls, model_dir, **kw):
        model_dir = Path(model_dir)
        return cls(load_float32(model_dir / "model.safetensors"), Config.load(model_dir), **kw)

    def configure(self, threads=DEFAULT_THREADS, simd=True, blocked=True, fused=True):
        """simd: AVX2/FMA dot products. blocked: weight tiles reused across prefill tokens. fused: SwiGLU inside
        the gate/up tasks instead of a serial pass. None changes results except simd (summation order)."""
        self._check(lib().ti_configure(self._m, threads, simd, blocked, fused))
        self.threads, self.simd, self.blocked, self.fused = threads, simd, blocked, fused

    def __len__(self):
        return lib().ti_len(self._m)

    def forward(self, tokens, start=None, all_logits=False):
        """Logits (T, V) for every token if all_logits, else (V,) for the last one."""
        tokens = np.ascontiguousarray(tokens, np.uint32).reshape(-1)
        start = len(self) if start is None else start
        out = np.empty((tokens.size, self.cfg.vocab_size) if all_logits else self.cfg.vocab_size, np.float32)
        self._check(lib().ti_forward(self._m, tokens.ctypes.data, tokens.size, start, out.ctypes.data, all_logits))
        return out

    def greedy(self, tokens, n, eos=None):
        """Prefill `tokens` from position 0, then decode up to n tokens one at a time."""
        logits, out = self.forward(tokens, start=0), []
        for _ in range(n):
            out.append(int(logits.argmax()))
            if out[-1] == eos or len(out) == n:
                break
            logits = self.forward([out[-1]])
        return out

    @staticmethod
    def _check(code):
        if code:
            raise ValueError(f"engine: {ERRORS.get(code, code)}")

    def close(self):
        if self._m:
            lib().ti_free(self._m)
            self._m = None

    __del__ = close
