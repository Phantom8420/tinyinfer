# DRAFT - research code, results unreviewed.
import pytest

from bench import engine_parity, parity
from tests.test_parity import TOLERANCE_FLOAT32
from tinyinfer import engine
from tinyinfer.download import model_dir


@pytest.fixture(scope="module", params=parity.MODELS)
def rows(request):
    if not engine.LIB_PATH.exists():
        pytest.skip("engine not built: cargo build --release")
    if not (model_dir(request.param) / "model.safetensors").exists():
        pytest.skip("model not downloaded: python -m tinyinfer.download")
    return engine_parity.measure(request.param)


@pytest.mark.parametrize("field", ["engine_vs_float64_max_abs_diff", "engine_vs_official_float32_max_abs_diff"])
def test_logits_within_float32_tolerance(rows, field):
    assert {r["prompt"]: r[field] for r in rows if not r[field] < TOLERANCE_FLOAT32} == {}


def test_greedy_64_tokens_identical_to_official(rows):
    checked = [r for r in rows if "greedy_identical" in r]
    assert len(checked) == len(parity.TEXTS)
    assert all(r["greedy_tokens"] == parity.GREEDY_TOKENS and r["greedy_identical"] for r in checked)
