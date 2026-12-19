from django.test import SimpleTestCase

from core.ml.mri_predictor import _predict_with_timeout, normalize_prediction_result
from core.models import MRICase, Patient


class MRIClassLabelContractTests(SimpleTestCase):
    def test_django_choices_describe_cdr_one_as_dementia(self):
        # Patient stages describe the patient's clinical record, not the MRI model.
        self.assertEqual(Patient.Stage.DEMENTIA, "dementia")
        self.assertEqual(Patient.Stage.DEMENTIA.label, "Dementia (CDR ≥ 1)")
        self.assertEqual(
            set(MRICase.AssessmentLevel.values), {"non_impaired", "impaired"},
            "New MRI results are binary; the retired three-class labels are gone.",
        )
        self.assertNotIn("moderate_severe", Patient.Stage.values)

    def test_binary_result_is_normalized_at_boundary(self):
        for predicted, expected in (("Impaired", "impaired"), ("Non-impaired", "non_impaired")):
            with self.subTest(predicted=predicted):
                level, probabilities = normalize_prediction_result({
                    "predicted_class": predicted,
                    "probabilities": {"Non-impaired": 0.3, "Impaired": 0.7},
                })
                self.assertEqual(level, expected)
                self.assertEqual(probabilities, {"Non-impaired": 0.3, "Impaired": 0.7})

    def test_retired_three_class_cases_cannot_be_run_again(self):
        retired = (
            ("research_preprocessed_128", {}),
            ("fusion_model", {"fusion_version": "fusion-v1-r4-xgb-mmse"}),
            ("", {}),
        )
        for input_mode, clinical in retired:
            with self.subTest(input_mode=input_mode), self.assertRaisesRegex(RuntimeError, "retired"):
                _predict_with_timeout("/tmp/scan.nii.gz", clinical, input_mode=input_mode)
