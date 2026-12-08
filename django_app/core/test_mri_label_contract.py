from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from core.ml.mri_predictor import _predict_with_timeout, normalize_prediction_result
from core.models import MRICase, Patient


class MRIClassLabelContractTests(SimpleTestCase):
    def test_django_choices_describe_cdr_one_as_dementia(self):
        self.assertEqual(Patient.Stage.DEMENTIA, "dementia")
        self.assertEqual(Patient.Stage.DEMENTIA.label, "Dementia (CDR ≥ 1)")
        self.assertEqual(MRICase.AssessmentLevel.DEMENTIA, "dementia")
        self.assertNotIn("moderate_severe", Patient.Stage.values)

    def test_legacy_artifact_output_is_normalized_at_boundary(self):
        assessment_level, probabilities = normalize_prediction_result({
            "predicted_class": "Moderate_Severe",
            "probabilities": {
                "Non_Demented": 0.1,
                "Early_Impairment": 0.2,
                "Moderate_Severe": 0.7,
            },
        })

        self.assertEqual(assessment_level, Patient.Stage.DEMENTIA)
        self.assertEqual(probabilities["Dementia"], 0.7)
        self.assertNotIn("Moderate_Severe", probabilities)

    def test_research_artifact_dementia_output_is_normalized_at_boundary(self):
        assessment_level, probabilities = normalize_prediction_result({
            "predicted_class": "Dementia",
            "probabilities": {
                "Non_Demented": 0.1,
                "Early_Impairment": 0.2,
                "Dementia": 0.7,
            },
        })

        self.assertEqual(assessment_level, Patient.Stage.DEMENTIA)
        self.assertEqual(probabilities["Dementia"], 0.7)

    @override_settings(
        MRI_RESEARCH_128_CHECKPOINT=Path("/tmp/frozen-r4.pt"),
        MRI_RESEARCH_128_CHECKPOINT_SHA256="verified-r4",
    )
    @patch("ml.mri.research_inference.predict_preprocessed_128")
    def test_research_input_mode_routes_to_r4_adapter(self, predict):
        predict.return_value = {
            "predicted_class": "Non_Demented",
            "probabilities": {
                "Non_Demented": 0.8,
                "Early_Impairment": 0.1,
                "Dementia": 0.1,
            },
        }

        result = _predict_with_timeout(
            "/tmp/research.nii.gz",
            {"MMSE": 24.0},
            input_mode="research_preprocessed_128",
        )

        self.assertEqual(result["predicted_class"], "Non_Demented")
        predict.assert_called_once_with(
            nii_path="/tmp/research.nii.gz",
            checkpoint_path=Path("/tmp/frozen-r4.pt"),
            expected_sha256="verified-r4",
        )
