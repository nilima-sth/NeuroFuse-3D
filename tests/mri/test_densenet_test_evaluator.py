"""Pure safeguards used by the write-once DenseNet test evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_mri_densenet121_corrected_test import wilson_interval  # noqa: E402


def test_wilson_interval_contains_observed_accuracy():
    lower, upper = wilson_interval(75, 120)
    assert lower < 0.625 < upper
    assert lower == pytest.approx(0.5357, abs=5e-4)
    assert upper == pytest.approx(0.7065, abs=5e-4)


@pytest.mark.parametrize("correct,total", [(-1, 120), (121, 120), (0, 0)])
def test_wilson_interval_rejects_invalid_counts(correct, total):
    with pytest.raises(ValueError):
        wilson_interval(correct, total)
