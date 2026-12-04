# DRAFT - research code, results unreviewed.
"""Engine checks on random tiny models: no download needed, but the library must be built (cargo build --release)."""
import dataclasses
import itertools

import numpy as np
import pytest

from reference import forward as ref
from tinyinfer import engine
from tinyinfer.config import Config

pytestmark = pytest.mark.skipif(not engine.LIB_PATH.exists(), reason="engine not built: cargo build --release")

SIMD = [False, True]
# Every switch combination the optimisation log uses, plus odd thread counts.
SETTINGS = [dict(threads=t, simd=s, blocked=b, fused=f)
            for t, s, (b, f) in itertools.product([1, 3], SIMD, [(False, False), (True, False), (True, True)])]


def tiny(kv_heads=2, tied=True, vocab=97, d_model=48, n_heads=6, layers=3, seed=0):
    cfg = Config.from_hf({
        "vocab_size": vocab, "hidden_size": d_model, "intermediate_size": 80, "num_hidden_layers": layers,
        "num_attention_heads": n_heads, "num_key_value_heads": kv_heads, "rms_norm_eps": 1e-5,
        "max_position_embeddings": 128, "tie_word_embeddings": tied, "rope_theta": 1e4,
    })
    rng = np.random.default_rng(seed)
    w = {}
    for name, shape in engine.expected_shapes(cfg).items():
        w[name] = (1 + 0.1 * rng.standard_normal(shape) if len(shape) == 1 else 0.2 * rng.standard_normal(shape))
    return {k: v.astype(np.float32) for k, v in w.items()}, cfg


def prompt(n, vocab=97, seed=1):
    return np.random.default_rng(seed).integers(0, vocab, n)


def exact(w, cfg, tokens):
    return ref.forward({k: v.astype(np.float64) for k, v in w.items()}, cfg, tokens)


def test_rope_tables_match_reference():
    for a, b in zip(engine.rope_tables(300, 64, 1e5), ref.rope_tables(300, 64, 1e5)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("kv_heads", [1, 2, 3, 6])
@pytest.mark.parametrize("tied", [True, False])
def test_matches_float64_reference(kv_heads, tied):
    w, cfg = tiny(kv_heads, tied)
    tokens = prompt(40)
    want = exact(w, cfg, tokens)
    assert np.abs(want).max() > 1
    for s in SETTINGS:
        # max_chunk 7 splits the prompt into chunks of 7, with a remainder.
        got = engine.Engine(w, cfg, max_seq=64, max_chunk=7, **s).forward(tokens, all_logits=True)
        assert np.abs(got - want).max() < 1e-4, s


def test_settings_change_rounding_only_through_the_kernel():
    """Threads, blocking and fusion regroup work but never change an output's arithmetic."""
    w, cfg = tiny()
    tokens = prompt(40)
    for simd in SIMD:
        outs = [engine.Engine(w, cfg, max_seq=64, max_chunk=16, threads=t, simd=simd, blocked=b, fused=f)
                .forward(tokens, all_logits=True) for t in (1, 2, 5) for b in (False, True) for f in (False, True)]
        assert all(np.array_equal(outs[0], o) for o in outs[1:])


def test_grouped_query_attention_equals_multi_head_with_repeated_kv():
    w, cfg = tiny(kv_heads=2)
    group, d = cfg.n_heads // cfg.n_kv_heads, cfg.head_dim
    mha = dict(w)
    for i in range(cfg.n_layers):
        for p in ("k_proj", "v_proj"):
            k = w[f"model.layers.{i}.self_attn.{p}.weight"]
            mha[f"model.layers.{i}.self_attn.{p}.weight"] = np.repeat(k.reshape(-1, d, k.shape[1]), group, 0).reshape(-1, k.shape[1])
    cfg_mha = dataclasses.replace(cfg, n_kv_heads=cfg.n_heads)
    tokens = prompt(30)
    for simd in SIMD:
        a = engine.Engine(w, cfg, max_seq=64, simd=simd).forward(tokens, all_logits=True)
        b = engine.Engine(mha, cfg_mha, max_seq=64, simd=simd).forward(tokens, all_logits=True)
        assert np.array_equal(a, b)


@pytest.mark.parametrize("s", SETTINGS)
def test_no_future_leakage(s):
    w, cfg = tiny()
    tokens = prompt(40)
    changed = tokens.copy()
    changed[25] = (changed[25] + 1) % cfg.vocab_size
    e = engine.Engine(w, cfg, max_seq=64, max_chunk=8, **s)
    a, b = e.forward(tokens, start=0, all_logits=True), e.forward(changed, start=0, all_logits=True)
    assert np.array_equal(a[:25], b[:25])
    assert (np.abs(a[25:] - b[25:]).max(axis=1) > 0).all()


@pytest.mark.parametrize("s", SETTINGS)
def test_cached_decode_equals_full_recompute(s):
    w, cfg = tiny()
    tokens = prompt(40)
    e = engine.Engine(w, cfg, max_seq=64, max_chunk=8, **s)
    full = e.forward(tokens, start=0, all_logits=True)
    step = [e.forward(tokens[:11], start=0)] + [e.forward(tokens[i:i + 1]) for i in range(11, 40)]
    assert len(e) == 40
    assert np.array_equal(np.array(step), full[10:])


@pytest.mark.parametrize("s", SETTINGS)
def test_rope_positions_after_cache_rewind(s):
    w, cfg = tiny()
    a, b, c = prompt(13, seed=2), prompt(9, seed=3), prompt(11, seed=4)
    e = engine.Engine(w, cfg, max_seq=64, max_chunk=8, **s)
    e.forward(np.concatenate([a, b]), start=0)
    reused = e.forward(c, start=len(a), all_logits=True)  # overwrites b's positions
    fresh = engine.Engine(w, cfg, max_seq=64, max_chunk=8, **s).forward(np.concatenate([a, c]), all_logits=True)
    assert len(e) == len(a) + len(c)
    assert np.array_equal(reused, fresh[len(a):])


def test_greedy_matches_reference():
    w, cfg = tiny()
    tokens = prompt(12)
    assert engine.Engine(w, cfg, max_seq=64).greedy(tokens, 20) == ref.greedy(w, cfg, tokens, 20)[0]


def test_errors():
    w, cfg = tiny()
    e = engine.Engine(w, cfg, max_seq=16)
    e.forward(prompt(5))
    for tokens, start in [([1], 6), ([1] * 12, 5), ([97], 0), ([], 0)]:
        with pytest.raises(ValueError):
            e.forward(tokens, start=start)
    assert len(e) == 5
    with pytest.raises(ValueError):
        e.configure(threads=0)
    bad = dict(w, **{"model.norm.weight": np.ones(47, np.float32)})
    with pytest.raises(ValueError):
        engine.Engine(bad, cfg)
    with pytest.raises(ValueError):
        engine.Engine(w, cfg, max_seq=cfg.max_seq + 1)
