"""Leakage, temporal provenance, fallback and promotion guards for v2."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.clinical import BASELINE_FEATURES
from mri.fusion.nested_blend import (
    PROBABILITY_COLUMNS, blend_probabilities, build_nested_plan, external_workspace,
    freeze_artifacts, load_frozen_bundle, metrics, probability_matrix,
    promotion_gate, select_blend, validate_development,
)
from mri.fusion.temporal_matching import (
    COGNITIVE_V2, TIMED_FEATURES, MissingAwareClinicalTransform,
    match_prior_measurements, rebuild_development_clinical,
)


def cohort(n=90):
    rows = []
    for i in range(n):
        target = i % 3
        row = dict(oasis_id=f"subject-{i}", relative_path=f"c{target}/{i}.nii.gz",
                   target_class=target, target_label=["Non-Demented", "Early Impairment", "Dementia"][target],
                   split="train", scan_days_to_visit=100., cdr_days_to_visit=120.)
        row.update(dict(zip(BASELINE_FEATURES, [65.0 + i / 100, 1., 16., 33., 0., 0.])))
        for feature in TIMED_FEATURES:
            row[feature], row[f"{feature}__lag_days"] = float(i % 5), 10.
        rows.append(row)
    return pd.DataFrame(rows)


def test_match_uses_latest_observed_prior_feature_and_excludes_post_mri_values():
    reference = cohort(1)
    source = pd.DataFrame(dict(OASISID=["subject-0"] * 4, days_to_visit=[20, 80, 95, 110],
                               score=[5., 8., np.nan, 99.], other=[1., np.nan, 4., 99.]))
    values, trace = match_prior_measurements(reference, source, feature_map={"score": "animal_fluency", "other": "srt_free"})
    assert values.animal_fluency.iloc[0] == 8
    assert values.srt_free.iloc[0] == 4
    assert values.animal_fluency__lag_days.iloc[0] == 20
    assert values.srt_free__lag_days.iloc[0] == 5
    assert trace.source_day.tolist() == [80., 95.]
    assert trace.cutoff_day.eq(100).all()
    assert trace.future_candidates_excluded.eq(1).all()


def test_old_or_missing_or_invalid_measurements_remain_missing():
    reference = cohort(1)
    source = pd.DataFrame(dict(OASISID=["subject-0"] * 3, days_to_visit=[-100, 80, 90], score=[7., np.nan, -1.]))
    values, trace = match_prior_measurements(reference, source, feature_map={"score": "animal_fluency"}, maximum_days=180)
    assert values.animal_fluency.isna().all()
    assert values.animal_fluency__lag_days.isna().all()
    assert not trace.observed.any()


def test_depression_unknown_code_is_not_a_positive_case():
    source = pd.DataFrame(dict(OASISID=["subject-0"] * 2, days_to_visit=[80., 90.], DEP=[0., 9.]))
    values, _ = match_prior_measurements(cohort(1), source, feature_map={"DEP": "depression"})
    assert values.depression.iloc[0] == 0
    assert values.depression__lag_days.iloc[0] == 20


def test_matching_conflicting_duplicate_and_invalid_reference_fail_closed():
    source = pd.DataFrame(dict(OASISID=["subject-0"] * 2, days_to_visit=[80., 80.], score=[0., 9.]))
    with pytest.raises(ValueError, match="conflicting"):
        match_prior_measurements(cohort(1), source, feature_map={"score": "animal_fluency"})
    with pytest.raises(ValueError, match="finite"):
        match_prior_measurements(cohort(1).assign(scan_days_to_visit=np.nan), source, feature_map={"score": "animal_fluency"})


def test_clinical_rebuild_rejects_held_out_rows_before_source_matching():
    with pytest.raises(ValueError, match="training rows only"):
        rebuild_development_clinical(cohort(1).assign(split="test"), pd.DataFrame(), pd.DataFrame())


def test_missingness_transform_does_not_fit_held_statistics_and_roundtrips():
    fit = cohort(12)
    fit.loc[0, "animal_fluency"] = np.nan
    fit.loc[0, "animal_fluency__lag_days"] = np.nan
    processor = MissingAwareClinicalTransform.fit(fit)
    before = processor.to_dict()
    held = cohort(3).assign(split="validation", animal_fluency=10000.)
    matrix = processor.transform(held)
    assert processor.to_dict() == before
    assert processor.clinical.medians["animal_fluency"] == fit.animal_fluency.median()
    restored = MissingAwareClinicalTransform.from_dict(before)
    assert np.array_equal(matrix, restored.transform(held))
    assert np.isfinite(matrix).all()
    with pytest.raises(ValueError, match="training rows only"):
        MissingAwareClinicalTransform.fit(held)


@pytest.mark.parametrize("lag", [-1., 181., np.nan])
def test_observed_value_requires_an_eligible_source_lag(lag):
    fit = cohort(12)
    processor = MissingAwareClinicalTransform.fit(fit)
    invalid = cohort(1).assign(animal_fluency__lag_days=lag)
    with pytest.raises(ValueError, match="eligible source date"):
        processor.transform(invalid)


def test_nested_outer_subjects_never_enter_any_inner_training_or_checkpoint_selection():
    source = cohort()
    plan = build_nested_plan(source, seed=42, outer_folds=3, inner_folds=3)
    held = []
    for stage in plan["stages"]:
        outer = set(stage["held_subjects"])
        held.extend(outer)
        inner_held_all = []
        for job in stage["jobs"]:
            train = set(job["training"].loc[job["training"].split.eq("train"), "oasis_id"])
            checkpoint = set(job["training"].loc[job["training"].split.eq("validation"), "oasis_id"])
            inner_held = set(job["inner_held"].oasis_id)
            assert not (outer & (train | checkpoint | inner_held))
            assert not train & checkpoint
            assert not inner_held & (train | checkpoint)
            assert set(job["inner_fit_subjects"]) == train | checkpoint
            inner_held_all.extend(inner_held)
        assert sorted(inner_held_all) == sorted(stage["fit_subjects"])
    assert sorted(held) == sorted(source.oasis_id)


def test_development_guard_rejects_changed_targets_and_original_held_identities():
    frame = cohort()
    original = pd.concat([frame, cohort(1).assign(oasis_id="old-test", relative_path="old-test.nii.gz", split="test")])
    validate_development(frame, original, expected=len(frame))
    poisoned = frame.copy()
    poisoned.loc[0, "target_class"] = 2
    with pytest.raises(ValueError, match="identity/target changed"):
        validate_development(poisoned, original, expected=len(frame))
    poisoned = frame.copy()
    poisoned.loc[0, ["oasis_id", "relative_path"]] = ["old-test", "old-test.nii.gz"]
    with pytest.raises(ValueError, match="held-out"):
        validate_development(poisoned, original, expected=len(frame))


def test_probabilities_align_by_scan_identity_and_reject_missing_extra_or_duplicate_rows():
    frame = cohort(3)
    pred = frame[["oasis_id", "relative_path"]].copy()
    pred[PROBABILITY_COLUMNS] = np.eye(3)
    assert np.array_equal(probability_matrix(frame, pred.iloc[::-1]), np.eye(3))
    with pytest.raises(ValueError):
        probability_matrix(frame, pd.concat([pred.iloc[:2], pred.iloc[:1]]))
    with pytest.raises(ValueError):
        probability_matrix(frame, pred.iloc[:2])
    with pytest.raises(ValueError):
        probability_matrix(frame, pred.assign(relative_path="wrong.nii.gz"))


def test_absent_cognition_cannot_override_mri_and_selection_rejects_test_rows():
    frame = cohort(3)
    frame.loc[0, list(COGNITIVE_V2)] = np.nan
    mri = np.tile([.8, .1, .1], (3, 1))
    clinical = np.tile([.1, .1, .8], (3, 1))
    p = blend_probabilities(mri, clinical, frame, .5)
    assert np.array_equal(p[0], mri[0])
    assert np.allclose(p[1], [.45, .1, .45])
    result = select_blend(frame, mri, mri, [.0, .25, .5])
    assert result["selected"]["clinical_weight"] == 0
    with pytest.raises(ValueError, match="training rows only"):
        select_blend(frame.assign(split="test"), mri, clinical, [.5])


def test_higher_accuracy_alone_cannot_pass_promotion():
    baseline = dict(accuracy=.5, macro_f1=.45, dementia_recall=.4)
    assert not promotion_gate(baseline, dict(accuracy=.6, macro_f1=.44, dementia_recall=.4))["passed"]
    assert not promotion_gate(baseline, dict(accuracy=.6, macro_f1=.5, dementia_recall=.3))["passed"]


def test_freeze_refuses_unimproved_models_and_load_checks_tampering_and_cohort_overlap(tmp_path):
    workspace = tmp_path / "run"
    workspace.mkdir()
    artifact = workspace / "weights.pt"
    artifact.write_bytes(b"test fixture; never loaded as a model")
    baseline = dict(accuracy=.5, macro_f1=.45, dementia_recall=.4)
    report = dict(mri_only=baseline, fusion=baseline)
    selection = dict(selected=dict(clinical_weight=.5))
    with pytest.raises(ValueError, match="promotion gate"):
        freeze_artifacts(workspace, artifact_paths=[artifact], selection=selection,
                         nested_report=report, development=cohort(), input_hashes={})
    assert not (workspace / "frozen_model.json").exists()
    report["fusion"] = dict(accuracy=.6, macro_f1=.5, dementia_recall=.5)
    (workspace / "protocol.json").write_text(json.dumps(dict(excluded_original_subjects=["old-test", "previous-evaluation"])))
    freeze_artifacts(workspace, artifact_paths=[artifact], selection=selection,
                     nested_report=report, development=cohort(), input_hashes={})
    assert load_frozen_bundle(workspace, {"new-external"})["original_test_accesses"] == 0
    for subject in ["subject-0", "old-test", "previous-evaluation"]:
        with pytest.raises(ValueError, match="overlaps"):
            load_frozen_bundle(workspace, {subject})
    artifact.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        load_frozen_bundle(workspace, {"new-external"})


def test_generated_files_cannot_be_put_in_codebase(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        external_workspace(ROOT / "data/new_training", ROOT)
    assert external_workspace(tmp_path, ROOT) == tmp_path.resolve()


def test_full_runner_nesting_selection_freeze_and_completed_run_guard(tmp_path, monkeypatch):
    """Exercise orchestration with tiny CPU clinical fits and stub MRI jobs.

    The stub replaces only expensive image training; real subject alignment,
    clinical cross-fitting, blend selection, metrics, gate and freeze execute.
    """
    import importlib.util
    from mri.fusion.clinical import file_sha256
    from mri.fusion.nested_blend import atomic_json
    spec = importlib.util.spec_from_file_location("nested_blend_runner_test", ROOT / "scripts/run_mri_nested_blend.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    source = cohort(120)
    source["age_at_visit"] = 40 + 30 * source.target_class
    plan = build_nested_plan(source, seed=42, outer_folds=2, inner_folds=3)
    workspace = tmp_path / "run"
    workspace.mkdir()
    source.to_csv(workspace / "development_clinical.csv", index=False)
    jobs, stages = [], []
    for stage in plan["stages"]:
        record = {k: v for k, v in stage.items() if k != "jobs"}
        record["job_ids"] = []
        for job in stage["jobs"]:
            directory = workspace / "jobs" / job["job_id"]
            directory.mkdir(parents=True)
            manifests = {}
            for kind in ["training", "inner_held", "outer_held"]:
                path = directory / f"{kind}.csv"
                job[kind].to_csv(path, index=False)
                manifests[kind] = str(path)
            jobs.append(dict(job_id=job["job_id"], seed=job["seed"], stage=stage["name"],
                             inner_fit_subjects=job["inner_fit_subjects"], manifests=manifests))
            record["job_ids"].append(job["job_id"])
        stages.append(record)
    protocol = dict(input_sha256={}, generated_input_sha256={}, stages=stages, jobs=jobs,
                    expected_cnn_jobs=len(jobs), excluded_original_subjects=["original-test"],
                    config=dict(experiment=dict(seed=42), blend=dict(clinical_weights=[0., .5, 1.],
                        clinical_classifier=dict(learning_rate=.1, max_iter=30, max_leaf_nodes=3,
                                                 min_samples_leaf=2, l2_regularization=.1, early_stopping=False))))
    atomic_json(workspace / "protocol.json", protocol)
    called = []

    def fake_gpu_job(command, **kwargs):
        job_id = command[-1]
        job = next(j for j in jobs if j["job_id"] == job_id)
        directory = workspace / "jobs" / job_id
        outputs = []
        for kind in ["inner_held", "outer_held"]:
            frame = pd.read_csv(job["manifests"][kind])
            if frame.empty:
                continue
            out = frame[["oasis_id", "relative_path"]].copy()
            out[PROBABILITY_COLUMNS] = np.tile([.6, .25, .15], (len(out), 1))
            path = directory / f"{kind}_probabilities.csv"
            out.to_csv(path, index=False)
            outputs.append(path)
        if job["stage"] == "final":
            path = directory / "inference_weights.pt"
            path.write_bytes(b"GPU training stub; never loaded as weights")
            outputs.append(path)
        atomic_json(directory / "completed.json", dict(job_id=job_id, output_sha256={str(p): file_sha256(p) for p in outputs}))
        called.append(job_id)

    monkeypatch.setattr(runner.subprocess, "run", fake_gpu_job)
    runner.run(workspace)
    assert len(called) == 9
    assert len(set(called)) == 9
    nested = json.loads((workspace / "nested_validation_report.json").read_text())
    assert nested["subjects"] == 120
    assert nested["promotion_gate"]["passed"]
    assert nested["original_test_accesses"] == 0
    assert len(nested["outer_folds"]) == 2
    frozen = load_frozen_bundle(workspace, {"external-participant"})
    assert frozen["clinical_weight"] > 0
    assert len([p for p in frozen["artifact_sha256"] if p.endswith("inference_weights.pt")]) == 3
    runner.run(workspace)
    assert len(called) == 9  # Completed frozen runs cannot silently repeat or retrain.
