# DRAFT - research code, results unreviewed.
"""Forward-pass checks that need no downloaded weights."""
import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from reference import forward as ref
from reference import oracle
from tinyinfer.config import Config

HF = dict(
    vocab_size=97, hidden_size=48, intermediate_size=80, num_hidden_layers=3, num_attention_heads=6,
    rms_norm_eps=1e-5, max_position_embeddings=128, attention_bias=False, mlp_bias=False,
)


def config(**changes):
    return Config.from_hf({**HF, "num_key_value_heads": 2, "tie_word_embeddings": True, "rope_theta": 1e4} | changes)


@pytest.mark.parametrize("kv_heads", [1, 2, 3, 6])
@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("theta", [10000.0, 100000.0])
def test_random_tiny_llama_matches_oracle(kv_heads, tied, theta):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        **HF, num_key_value_heads=kv_heads, tie_word_embeddings=tied, attn_implementation="eager",
        rope_parameters={"rope_type": "default", "rope_theta": theta},
    )).eval()
    cfg = config(num_key_value_heads=kv_heads, tie_word_embeddings=tied, rope_theta=theta)
    w = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    tokens = np.random.default_rng(1).integers(0, 97, 40)
    want = oracle.logits(model, tokens)
    assert np.abs(want).max() > 0.1
    assert np.abs(ref.forward(w, cfg, tokens) - want).max() < 1e-5


def test_rope_preserves_norm_and_depends_only_on_relative_position():
    q, k = np.random.default_rng(0).standard_normal((2, 1, 1, 8)).astype(np.float32)
    cos, sin = ref.rope_tables(64, 8, 1e4)
    rq, rk = (ref.apply_rope(np.repeat(x, 64, axis=1), cos, sin)[0] for x in (q, k))
    np.testing.assert_allclose(np.linalg.norm(rq, axis=-1), np.linalg.norm(q), rtol=1e-5)
    dots = rq @ rk.T
    for offset in (0, 3, -5):
        diag = np.diagonal(dots, offset)
        np.testing.assert_allclose(diag, diag[0], atol=2e-5)
    assert np.ptp(dots) > 0.1


def test_rms_norm_known_value():
    x = np.array([[3.0, 4.0]], np.float32)
    got = ref.rms_norm(x, np.array([2.0, 1.0], np.float32), 0.0)
    np.testing.assert_allclose(got, [[6 / np.sqrt(12.5), 4 / np.sqrt(12.5)]], rtol=1e-6)


@pytest.mark.parametrize("tokens", [[], [97], [-1], [0] * 129])
def test_invalid_tokens_are_rejected(tokens):
    with pytest.raises(ValueError):
        ref.forward({}, config(), tokens)


@pytest.mark.parametrize("bad", [
    {"hidden_act": "gelu"}, {"rope_scaling": {"type": "linear"}}, {"attention_bias": True}, {"num_key_value_heads": 4},
])
def test_unsupported_config_is_rejected(bad):
    with pytest.raises(ValueError):
        config(**bad)
