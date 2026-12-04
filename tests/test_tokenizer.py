# DRAFT - research code, results unreviewed.
import pytest
from transformers import AutoTokenizer

from bench.parity import MODELS, TEXTS
from tinyinfer.download import MANIFEST, model_dir
from tinyinfer.tokenizer import Tokenizer


@pytest.mark.parametrize("name", MODELS)
def test_matches_official_tokenizer(name):
    if not (model_dir(name) / "tokenizer.json").exists():
        pytest.skip("model not downloaded: python -m tinyinfer.download")
    ours, official = Tokenizer(model_dir(name)), AutoTokenizer.from_pretrained(model_dir(name), local_files_only=True)
    for text in [*TEXTS.values(), "", "  two  spaces\t\n\n", "<|endoftext|>x", "\U0001d54f"]:
        ids = ours.encode(text)
        assert ids == official(text)["input_ids"], text
        assert ours.decode(ids) == text


def test_draft_and_target_share_a_tokenizer():
    a, b = (MANIFEST[m]["files"]["tokenizer.json"]["sha256"] for m in MODELS)
    assert a == b
