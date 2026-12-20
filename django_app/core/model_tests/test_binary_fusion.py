"""Binary inference threshold, provenance and clinician-only persistence checks."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from ml.mri import binary_fusion
from ..ml.mri_predictor import _predict_with_timeout, normalize_prediction_result
from ..models import MRICase, ModelRun, Patient
from ..services.jobs import process_job
from ..test_factories import make_doctor, make_patient
from ..test_phase1 import nifti_upload


class BinaryFusionContractTests(SimpleTestCase):
    def test_modified_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/"model.json").write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'integrity'):
                binary_fusion.load_bundle(directory)

    def test_saved_threshold_is_used_instead_of_argmax(self):
        class Processor:
            def transform(self, frame):
                assert frame.mmse.iloc[0] == 0
                return np.zeros((1, 2))
        class Model:
            def predict_proba(self, features):
                assert features.shape == (1, 3)
                assert features[0, 0] == .7
                return np.array([[.55, .45]])
        metadata = dict(thresholds=dict(fusion=.40094223618507385), cnn_checkpoints=['cnn.pt'],
                        artifact_sha256={'cnn.pt': 'verified'})
        with patch.object(binary_fusion, 'load_bundle', return_value=(metadata, Processor(), Model())):
            result = binary_fusion.fuse_probability(.7, {'MMSE': 0}, artifact_dir='/unused')
        self.assertEqual(result['predicted_class'], 'Impaired')
        self.assertEqual(result['probabilities'], {'Non-impaired': .55, 'Impaired': .45})
        self.assertIn('MMSE', result['clinical_observed'])
        level, probabilities = normalize_prediction_result(result)
        self.assertEqual(level, 'impaired')
        self.assertEqual(len(probabilities), 2)
        result['predicted_class'] = 'Non-impaired'
        self.assertEqual(normalize_prediction_result(result)[0], 'non_impaired')

    @patch('ml.mri.binary_fusion.predict_binary_fusion')
    def test_binary_case_routes_to_new_ensemble_with_mmse(self, predict):
        predict.return_value = {'predicted_class': 'Impaired'}
        _predict_with_timeout('/tmp/scan.nii', {'MMSE': 22, 'fusion_version': 'fusion-binary-v1',
                              'original_filename': 'scan.nii'}, input_mode='fusion_model')
        self.assertEqual(predict.call_args.kwargs['clinical'], {'MMSE': 22})
        self.assertNotIn('checkpoint_path', predict.call_args.kwargs)


@override_settings(MRI_FUSION_ENABLED=True, MRI_DEMO_ENABLED=False)
class BinaryFusionWebTests(TestCase):
    def test_binary_worker_persists_two_probabilities_without_releasing_patient_result(self):
        doctor = make_doctor('binary-clinician@example.com')
        patient = make_patient(doctor, 'Synthetic Binary Patient')
        self.client.force_login(doctor)
        with tempfile.TemporaryDirectory() as directory, self.settings(MEDIA_ROOT=Path(directory)):
            response = self.client.post(reverse('screening_mri'), {
                'patient': patient.pk, 'scan_reference': 'BINARY-001', 'scan_file': nifti_upload(), 'MMSE': 22,
            })
            self.assertEqual(response.status_code, 302)
            case = MRICase.objects.get(scan_reference='BINARY-001')
            self.assertEqual(case.clinical_data['fusion_version'], binary_fusion.MODEL_VERSION)
            result = dict(predicted_class='Impaired', probabilities={'Non-impaired': .55, 'Impaired': .45},
                          model_name='Fusion Model', model_version=binary_fusion.MODEL_VERSION,
                          pipeline=binary_fusion.PIPELINE_VERSION, checkpoint_sha256=['a','b','c'],
                          fusion_sha256=binary_fusion.FUSION_SHA256, transform_sha256=binary_fusion.TRANSFORM_SHA256,
                          clinical_features_consumed=True, mmse_included=True, clinical_observed=['MMSE'],
                          clinical_missing=['apoe'], decision_threshold=.40094223618507385,
                          threshold_objective='validation F1', quality_control={'qc_status':'PASS'})
            with patch('core.ml.mri_predictor._predict_with_timeout', return_value=result):
                self.assertTrue(process_job(case.inference_job.pk))
            case.refresh_from_db()
            self.assertEqual(case.assessment_level, 'impaired')
            self.assertEqual(case.probabilities, result['probabilities'])
            self.assertEqual(case.model_run.output_payload['decision_threshold'], result['decision_threshold'])
            self.assertEqual(case.model_run.patient_review_status, ModelRun.PatientReviewStatus.PENDING)
            page = self.client.get(reverse('mri_case_detail', args=[case.pk]))
            self.assertContains(page, '55.00%')
            self.assertContains(page, '45.00%')
            self.assertContains(page, 'saved validation threshold')
            self.assertContains(page, '40.09%')
            self.assertContains(page, 'MRI review report')
            self.assertNotContains(page, 'Early_Impairment')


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
