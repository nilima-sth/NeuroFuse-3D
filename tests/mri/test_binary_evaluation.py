"""Threshold selection and repeated-subject metrics without final-test tuning."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mri.binary.evaluation import binary_metrics, fit_tabular, predict_tabular, select_threshold, subject_intervals
from mri.fusion.clinical import ALL_CLINICAL_FEATURES

# The XGBoost-based tests need the pinned environment (numpy 1.26.4, pandas 2.3.3, scikit-learn 1.5.2, xgboost 3.1.2).
XGB_HINT = "PYTHONPATH=src:. .venv-django/bin/python -m unittest discover -s tests/mri -t tests/mri -p 'test_binary_*.py'"


class BinaryEvaluationTests(unittest.TestCase):
    def test_threshold_comes_from_validation_f1_and_can_differ_from_half(self):
        y, p = [0, 0, 1, 1], [.1, .2, .3, .4]
        self.assertAlmostEqual(select_threshold(y, p), .3)
        self.assertAlmostEqual(select_threshold([1, 0, 0, 1], [.05, .15, .25, .35]), .35)
        for bad in ([np.nan, .2, .3, .4], [-.1, .2, .3, .4], [1.1, .2, .3, .4]):
            with self.assertRaises(ValueError):
                select_threshold(y, bad)

    def test_sensitivity_specificity_and_auc_use_the_correct_positive_class(self):
        result = binary_metrics([0, 0, 1, 1], [.1, .7, .6, .8], [0, 1, 1, 1])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["sensitivity"], 1.)
        self.assertEqual(result["specificity"], .5)
        self.assertEqual(result["roc_auc"], .75)
        self.assertEqual(result["f1"], .8)

    def test_confidence_intervals_resample_subjects_together_across_repeats(self):
        rows = []
        for repeat in range(3):
            for index, (y, p) in enumerate(zip([0, 0, 1, 1], [.1, .3, .7, .9])):
                rows.append(dict(repeat=repeat, oasis_id=f"p{index}", target_class=y,
                                 fusion_probability=p, fusion_prediction=int(p >= .4)))
        frame = pd.DataFrame(rows)
        result = subject_intervals(frame, ("fusion",), samples=12, confidence=.95, seed=42)["fusion"]
        self.assertEqual(result["subjects"], 4)
        self.assertEqual(result["repeats"], 3)
        self.assertEqual(result["metrics"]["f1"]["confidence_interval"], [1., 1.])
        with self.assertRaises(ValueError):
            subject_intervals(pd.concat([frame, frame.iloc[:1]]), ("fusion",), samples=2, confidence=.95, seed=42)

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "XGBoost not installed here; run in .venv-django: " + XGB_HINT)
    def test_tabular_models_keep_mmse_and_reject_validation_fitting(self):
        rows = []
        for i in range(24):
            row = {f:float(i % 3 + 1) for f in ALL_CLINICAL_FEATURES}
            row.update(mmse=float(i % 31), split="train", target_class=i % 2)
            rows.append(row)
        frame = pd.DataFrame(rows)
        frame.loc[0, "mmse"] = 0
        frame.loc[1, "mmse"] = np.nan
        p = np.linspace(.1, .9, len(frame))
        processor, models = fit_tabular(frame, p, dict(n_estimators=3, max_depth=2, n_jobs=1), 42)
        self.assertIn("mmse", processor.feature_names)
        original = processor.to_dict()
        held = frame.iloc[:4].copy().assign(split="validation", age_at_visit=999)
        predictions = predict_tabular(processor, models, held, p[:4])
        self.assertEqual(set(predictions), {"clinical_only", "mri_only", "fusion"})
        self.assertEqual(processor.to_dict(), original)
        self.assertTrue(np.isfinite(predictions["fusion"]).all())
        with self.assertRaises(ValueError):
            fit_tabular(held, p[:4], dict(n_estimators=3, n_jobs=1), 42)
        with tempfile.TemporaryDirectory() as directory:
            from xgboost import XGBClassifier
            path = Path(directory)/"model.ubj"
            models["fusion"].save_model(path)
            restored = XGBClassifier()
            restored.load_model(path)
            x = np.column_stack((p, processor.transform(frame)))
            np.testing.assert_array_equal(models["fusion"].predict_proba(x), restored.predict_proba(x))
