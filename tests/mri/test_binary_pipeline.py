"""Outer labels cannot select thresholds; completed stages and final access are locked."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from mri.binary import pipeline
from mri.binary.protocol import partition_plan
from mri.binary.protocol import sha256
from mri.fusion.clinical import ALL_CLINICAL_FEATURES

# The XGBoost-based tests need the pinned environment (numpy 1.26.4, pandas 2.3.3, scikit-learn 1.5.2, xgboost 3.1.2).
XGB_HINT = "PYTHONPATH=src:. .venv-django/bin/python -m unittest discover -s tests/mri -t tests/mri -p 'test_binary_*.py'"


class BinaryPipelineTests(unittest.TestCase):
    def test_locked_protocol_detects_metadata_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            path = workspace/"protocol.json"
            path.write_text(json.dumps(dict(input_sha256={}, generated_sha256={}, rule="fixed")))
            (workspace/"protocol.sha256").write_text(sha256(path))
            self.assertEqual(pipeline.read_protocol(workspace)["rule"], "fixed")
            path.write_text(json.dumps(dict(input_sha256={}, generated_sha256={}, rule="changed")))
            with self.assertRaisesRegex(ValueError, "locked protocol"):
                pipeline.read_protocol(workspace)

    def test_alignment_rejects_wrong_subjects_and_label_changes(self):
        frame = pd.DataFrame(dict(oasis_id=["a", "b"], relative_path=["a", "b"], target_class=[0, 1]))
        source = frame.copy().assign(probability=[.1, .9])
        np.testing.assert_array_equal(pipeline.aligned_probability(frame, source.iloc[::-1]), [.1, .9])
        with self.assertRaises(ValueError):
            pipeline.aligned_probability(frame, source.assign(target_class=[1, 0]))
        with self.assertRaises(ValueError):
            pipeline.aligned_probability(frame, source.assign(oasis_id=["x", "b"]))

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "XGBoost not installed here; run in .venv-django: " + XGB_HINT)
    def test_outer_held_labels_do_not_change_thresholds_or_fitted_models(self):
        frame = pd.DataFrame([{**{feature:float(i % 4 + 1) for feature in ALL_CLINICAL_FEATURES},
                               "oasis_id":f"p{i}", "relative_path":f"{i}.nii.gz",
                               "target_class":i % 2, "split":"train"} for i in range(120)])
        config = dict(seed=42, evaluation=dict(outer_folds=2, repeats=2, cnn_oof_folds=2,
                       threshold_validation_fraction=.2, checkpoint_validation_fraction=.2),
                      xgboost=dict(n_estimators=4, max_depth=2, n_jobs=1))
        stage = partition_plan(frame, config)[0]
        with tempfile.TemporaryDirectory() as directory:
            results, workspaces = [], []
            for flip in (False, True):
                workspace = Path(directory)/str(flip)
                workspaces.append(workspace)
                source = frame.copy()
                if flip:
                    source.loc[stage["held"], "target_class"] = 1-source.loc[stage["held"], "target_class"]
                for job in stage["jobs"]:
                    batches = []
                    for role, ids in (("oof", job["oof"]), ("validation", stage["validation"]), ("held", stage["held"])):
                        part = source.iloc[ids][["oasis_id", "relative_path", "target_class"]].copy()
                        part["role"] = role
                        part["probability"] = .2 + .6 * frame.iloc[ids].target_class.to_numpy()
                        batches.append(part)
                    folder = workspace / "jobs" / job["name"]
                    folder.mkdir(parents=True)
                    pd.concat(batches).to_csv(folder/"probabilities.csv", index=False)
                results.append(pipeline.finish_stage(workspace, dict(config=config), stage, source))
            self.assertEqual(results[0]["thresholds"], results[1]["thresholds"])
            self.assertEqual(results[0]["metrics"]["mri_only"]["f1"], 1.)
            self.assertEqual(results[1]["metrics"]["mri_only"]["f1"], 0.)
            for name in ("fusion.ubj", "clinical_only.ubj", "preprocessor.json"):
                self.assertEqual((workspaces[0]/"stages"/stage["name"]/name).read_bytes(),
                                 (workspaces[1]/"stages"/stage["name"]/name).read_bytes())
            with patch.object(pipeline, "fit_tabular", side_effect=AssertionError("must not refit completed fold")):
                cached = pipeline.finish_stage(workspaces[0], dict(config=config), stage, frame)
                self.assertEqual(cached["thresholds"], results[0]["thresholds"])

    def test_previously_used_subjects_are_rejected_and_final_evaluation_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace/"frozen").mkdir()
            (workspace/"frozen/excluded_final_subjects.json").write_text(json.dumps(["previously_seen"]))
            path = workspace/"new_cohort.csv"
            pd.DataFrame(dict(oasis_id=["previously_seen"], relative_path=["scan.nii.gz"], cdr_total=[0])).to_csv(path, index=False)
            with patch.object(pipeline, "read_protocol", return_value={}), patch.object(pipeline, "freeze", return_value={}):
                with self.assertRaisesRegex(ValueError, "previously used"):
                    pipeline.evaluate_once(workspace, path, workspace, "unused")
                self.assertEqual(json.loads((workspace/"final_test_access.json").read_text())["state"], "failed_requires_review")
                with self.assertRaises(FileExistsError):
                    pipeline.evaluate_once(workspace, path, workspace, "unused")

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "XGBoost not installed here; run in .venv-django: " + XGB_HINT)
    def test_complete_run_freezes_models_reclaims_fold_weights_and_resumes_without_refitting(self):
        frame = pd.DataFrame([{**{feature:float(i % 4 + 1) for feature in ALL_CLINICAL_FEATURES},
                               "oasis_id":f"p{i}", "relative_path":f"{i}.nii.gz",
                               "target_class":i % 2, "split":"train"} for i in range(120)])
        config = dict(seed=42, evaluation=dict(outer_folds=2, repeats=2, cnn_oof_folds=2,
                       threshold_validation_fraction=.2, checkpoint_validation_fraction=.2,
                       bootstrap_samples=4, confidence_level=.95),
                      xgboost=dict(n_estimators=2, max_depth=2, n_jobs=1))
        stages = partition_plan(frame, config)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            frame.to_csv(workspace/"cohort.csv", index=False)
            (workspace/"excluded_final_subjects.json").write_text(json.dumps(frame.oasis_id.tolist()))
            protocol = dict(config=config, stages=stages, cnn_jobs=10, input_sha256={}, generated_sha256={})
            path = workspace/"protocol.json"
            path.write_text(json.dumps(protocol))
            (workspace/"protocol.sha256").write_text(sha256(path))
            (workspace/"progress.json").write_text(json.dumps(dict(state="prepared")))
            for stage in stages:
                for job in stage["jobs"]:
                    (workspace/"jobs"/job["name"]).mkdir(parents=True)
            calls = []
            def fake_worker(protocol, workspace, python, arguments):
                name = arguments[-1]
                calls.append(name)
                stage = next(s for s in stages if any(j["name"] == name for j in s["jobs"]))
                job = next(j for j in stage["jobs"] if j["name"] == name)
                tables = []
                for role, ids in (("oof", job["oof"]), ("validation", stage["validation"]), ("held", stage["held"])):
                    part = frame.iloc[ids][["oasis_id", "relative_path", "target_class"]].copy()
                    part["role"] = role
                    part["probability"] = .2 + .6 * part.target_class
                    tables.append(part)
                folder = workspace/"jobs"/name
                pd.concat(tables).to_csv(folder/"probabilities.csv", index=False)
                (folder/"best.pt").write_bytes(b"synthetic model placeholder")
                (folder/"history.json").write_text("[]")
                (folder/"completed.json").write_text(json.dumps(dict(job=name, trained_from_scratch=True,
                    output_sha256={n:sha256(folder/n) for n in ("best.pt", "probabilities.csv", "history.json")})))
            with patch.object(pipeline, "run_worker", fake_worker):
                pipeline.run(workspace, "unused")
            self.assertEqual(len(calls), 10)
            report = json.loads((workspace/"development_report.json").read_text())
            self.assertIsNone(report["final_test_accuracy"])
            self.assertEqual(set(report["models"]), {"clinical_only", "mri_only", "fusion"})
            self.assertFalse(list((workspace/"jobs").glob("*/best.pt")))
            self.assertEqual(len(list((workspace/"frozen").glob("cnn_*.pt"))), 2)
            with patch.object(pipeline, "run_worker", side_effect=AssertionError("must not repeat training")):
                pipeline.run(workspace, "unused")
            frozen = json.loads((workspace/"frozen/model.json").read_text())
            frozen["thresholds"]["fusion"] = .99
            (workspace/"frozen/model.json").write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError, "frozen model metadata"):
                pipeline.freeze(workspace, protocol)
