# DRAFT - research code, results unreviewed.
import json

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from safetensors.torch import load_file
from safetensors.torch import save_file as save_torch

from tinyinfer.download import model_dir
from tinyinfer.safetensors import load_float32


def test_f32_f16_round_trip(tmp_path):
    a = np.random.default_rng(0).standard_normal((3, 5)).astype(np.float32)
    half = a[:, 0].astype(np.float16)
    save_file({"a": a, "b": half}, tmp_path / "x.safetensors")
    got = load_float32(tmp_path / "x.safetensors")
    assert np.array_equal(got["a"], a)
    assert np.array_equal(got["b"], half.astype(np.float32))


def test_every_bf16_bit_pattern(tmp_path):
    t = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    save_torch({"t": t}, tmp_path / "x.safetensors")
    np.testing.assert_array_equal(load_float32(tmp_path / "x.safetensors")["t"], t.float().numpy())


@pytest.mark.parametrize("header,data,length", [
    ({}, b"", 10**12),
    ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"\0" * 4, None),
    ({"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}, b"\0" * 8, None),
    ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, b"\0" * 8, None),
    ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 8, None),
    ({"a": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 4, None),
])
def test_malformed_files_are_rejected(tmp_path, header, data, length):
    h = json.dumps(header).encode()
    path = tmp_path / "bad.safetensors"
    path.write_bytes((len(h) if length is None else length).to_bytes(8, "little") + h + data)
    with pytest.raises(ValueError):
        load_float32(path)


@pytest.mark.parametrize("name", ["SmolLM2-135M", "SmolLM2-360M"])
def test_real_weights_match_official_loader(name):
    path = model_dir(name) / "model.safetensors"
    if not path.exists():
        pytest.skip("model not downloaded: python -m tinyinfer.download")
    got, want = load_float32(path), load_file(path)
    assert got.keys() == want.keys()
    for key, t in want.items():
        assert np.array_equal(got[key], t.float().numpy()), key
