"""Subject separation and held-once guarantees for MRI OOF fusion data."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.oof import build_oof_fold_plan  # noqa: E402


def fixture_frame() -> pd.DataFrame:
    rows = []
    # Keep the approved 561-row class distribution.
    for target, count in enumerate((309, 166, 86)):
        for index in range(count):
            subject = f"class{target}-{index:03d}"
            rows.append({
                "oasis_id": subject,
                "relative_path": f"class{target}/{subject}.nii.gz",
                "target_class": target,
                "target_label": ("Non-Demented", "Early Impairment", "Dementia")[target],
                "split": "train",
            })
    return pd.DataFrame(rows)


def test_oof_plan_holds_every_subject_once_and_never_in_fold_training():
    source = fixture_frame()
    plans, audit = build_oof_fold_plan(source)
    held = []
    for plan in plans:
        training_subjects = set(plan["training"]["oasis_id"])
        held_subjects = set(plan["held"]["oasis_id"])
        assert not training_subjects & held_subjects
        assert set(plan["training"]["split"]) == {"train", "validation"}
        assert set(plan["held"]["split"]) == {"validation"}
        assert set(plan["training"]["target_class"]) == {0, 1, 2}
        assert set(plan["held"]["target_class"]) == {0, 1, 2}
        held.extend(held_subjects)
    assert sorted(held) == sorted(source["oasis_id"])
    assert len(held) == len(set(held)) == 561
    assert audit["all_subjects_held_exactly_once"]
    assert audit["excluded_original_validation_rows"] == 120
    assert audit["excluded_original_test_rows"] == 120


def test_oof_plan_rejects_non_training_or_repeated_subject_rows():
    source = fixture_frame()
    source.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="original training"):
        build_oof_fold_plan(source)
    source = fixture_frame()
    source.loc[1, "oasis_id"] = source.loc[0, "oasis_id"]
    with pytest.raises(ValueError, match="unique scan per unique subject"):
        build_oof_fold_plan(source)
