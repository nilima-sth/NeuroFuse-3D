"""Tests for safe sequential OOF orchestration decisions."""

from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_mri_clinical_oof_pipeline.py"
SPEC = importlib.util.spec_from_file_location("run_mri_clinical_oof_pipeline", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_fold_command_starts_resumes_and_skips_without_overwriting(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(MODULE, "RUN_ROOT", tmp_path)
    fresh = MODULE.command_for_fold(0, epochs=60)
    assert fresh is not None and "--resume" not in fresh

    output = tmp_path / "fold_0"
    output.mkdir()
    (output / "last_checkpoint.pt").touch()
    resumed = MODULE.command_for_fold(0, epochs=60)
    assert resumed is not None and "--resume" in resumed

    (output / "fold_report.json").touch()
    (output / "outer_held_probabilities.csv").touch()
    assert MODULE.command_for_fold(0, epochs=60) is None
