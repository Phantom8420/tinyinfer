# DRAFT - research code, results unreviewed.
import pytest

from bench import parity
from tinyinfer.download import model_dir

# Algorithmic parity. The only known source is a 1-ulp difference between NumPy and PyTorch cos/sin.
TOLERANCE_FLOAT64 = 1e-5
# Includes the official code's own rounding error, which alone exceeds 1e-4 (docs/parity.md).
TOLERANCE_FLOAT32 = 5e-4


@pytest.fixture(scope="module", params=parity.MODELS)
def rows(request):
    if not (model_dir(request.param) / "model.safetensors").exists():
        pytest.skip("model not downloaded: python -m tinyinfer.download")
    return parity.measure(request.param)


@pytest.mark.parametrize("field,tolerance", [
    ("float64_max_abs_diff", TOLERANCE_FLOAT64), ("max_abs_diff", TOLERANCE_FLOAT32),
])
def test_logits_within_tolerance(rows, field, tolerance):
    assert {r["prompt"]: r[field] for r in rows if not r[field] < tolerance} == {}


def test_greedy_64_tokens_identical(rows):
    checked = [r for r in rows if "greedy_identical" in r]
    assert len(checked) == len(parity.TEXTS)
    assert all(r["greedy_tokens"] == 64 and r["greedy_identical"] for r in checked)
