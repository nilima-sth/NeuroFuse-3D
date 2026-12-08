"""Checks for aggregate metrics and conservative cohort-inventory decisions."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from review_mri_final_evaluation import (  # noqa: E402
    inventory_directory,
    review_saved_metrics,
    summarize_matrix,
    verify_hash,
    wilson_interval,
)


def test_r4_counts_reproduce_saved_metrics_and_uncertainty():
    result = summarize_matrix([[55, 12, 0], [14, 15, 6], [6, 7, 5]])
    assert result["correct"] == 75
    assert result["samples"] == 120
    assert result["accuracy"] == 0.625
    assert result["macro_f1"] == pytest.approx(0.5180860274088308)
    assert result["macro_recall"] == pytest.approx(0.5090815762457553)
    dementia = result["per_class"]["Dementia"]
    assert dementia["correct"] == 5
    assert dementia["support"] == 18
    assert dementia["recall"] == pytest.approx(5 / 18)
    assert result["accuracy_wilson_95_interval"] == pytest.approx([0.536, 0.706], abs=0.0005)
    # Independent reference interval already recorded by the DenseNet evaluator.
    assert wilson_interval(76, 120) == pytest.approx([0.5442242408550699, 0.7141706480999424])


def test_review_rejects_metrics_or_support_that_do_not_match_counts():
    summary = summarize_matrix([[55, 12, 0], [14, 15, 6], [6, 7, 5]])
    report = {
        "evaluation_status": "complete", "evaluation_runs": 1,
        "test_confusion_matrix": summary["confusion_matrix"],
        "test_per_class": summary["per_class"],
        "test_samples_expected": 120, "test_samples_evaluated": 120,
        "test_macro_roc_auc": 0.7237837154741533,
        "evaluated_at_utc": "2026-11-05T17:41:34.238257+00:00",
        **{f"test_{key}": summary[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
    }
    assert review_saved_metrics(report, [67, 35, 18])["saved_metrics_consistent"]
    with pytest.raises(ValueError, match="support"):
        review_saved_metrics(report, [66, 36, 18])
    report["test_accuracy"] = 0.9
    with pytest.raises(ValueError, match="accuracy"):
        review_saved_metrics(report, [67, 35, 18])


@pytest.mark.parametrize("matrix", [[], [[1]], [[0, 0, 0]] * 3, [[1.5, 0, 0], [0, 0, 0], [0, 0, 0]], [[-1, 0, 0]] * 3])
def test_invalid_confusion_matrices_are_rejected(matrix):
    with pytest.raises(ValueError):
        summarize_matrix(matrix)


def test_zero_support_has_no_confidence_interval():
    assert wilson_interval(0, 0) is None
    assert summarize_matrix([[1, 0, 0], [0, 0, 0], [0, 0, 0]])["per_class"]["Dementia"]["recall_wilson_95_interval"] is None
    with pytest.raises(ValueError):
        wilson_interval(2, 1)


def test_inventory_never_promotes_rejected_scans_or_unknown_files(tmp_path):
    for name in ["OAS100_MR_d1.nii.gz", "copy_OAS200_MR_d1.nii.gz", "OAS300_MR_d1.nii", "anonymous.nii.gz"]:
        (tmp_path / name).touch()
    inventory = inventory_directory(tmp_path, {"OAS100"}, {"OAS100", "OAS200"})
    assert inventory["provenance_counts"] == {
        "original_split_subject": 1, "excluded_original_subject": 1,
        "new_subject_candidate": 1, "unidentified_provenance": 1,
    }
    assert inventory["new_subject_candidate_count"] == 1
    assert inventory["eligibility_established"] is False


def test_changed_checkpoint_fails_integrity_check(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"original")
    expected = hashlib.sha256(b"original").hexdigest()
    assert verify_hash(path, expected)["matches_frozen_record"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_hash(path, expected)
