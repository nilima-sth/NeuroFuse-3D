from django.test import SimpleTestCase

from core.ml.mri_predictor import normalize_prediction_result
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
