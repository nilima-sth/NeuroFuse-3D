"""Fusion input contracts, durable worker routing, provenance and clinician-only results."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from ml.mri.fusion_contract import ARTIFACTS, PREPROCESSING_FINGERPRINT
from ml.mri.binary_fusion import MODEL_NAME, MODEL_VERSION, PIPELINE_VERSION, FUSION_SHA256
from ml.mri.fusion_inference import _load_bundle, clinical_frame
from ml.mri.fusion_preprocessing import _verified_reference, prepare_fusion_scan

from .forms import MRICaseForm
from .ml.mri_predictor import _predict_with_timeout
from .models import InferenceJob, MRICase, ModelRun
from .services.jobs import process_job
from .test_factories import make_doctor, make_patient
from .test_phase1 import nifti_upload


class FusionInputContractTests(SimpleTestCase):
    def test_mmse_and_other_web_fields_map_to_training_columns_without_losing_zero(self):
        row = clinical_frame({"MMSE": 0, "sex": 2, "momdem": 0, "tma": 25, "apoe": 0})
        self.assertEqual(row.at[0, "mmse"], 0)
        self.assertEqual(row.at[0, "sex"], 2)
        self.assertEqual(row.at[0, "mother_dementia_history"], 0)
        self.assertEqual(row.at[0, "apoe"], 0)
        self.assertEqual(row.at[0, "trail_making_a"], 25)
        self.assertTrue(np.isnan(row.at[0, "srt_free"]))

    def test_missing_mmse_remains_missing_for_frozen_imputation(self):
        self.assertTrue(np.isnan(clinical_frame({}).at[0, "mmse"]))

    def test_invalid_mmse_infinite_values_and_target_inputs_are_rejected(self):
        for values in ({"MMSE": 31}, {"MMSE": -1}, {"age_at_visit": float("inf")}, {"CDRTOT": 1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                clinical_frame(values)

    def test_artifact_tampering_fails_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "mri_clinical_mmse_model.ubj").write_bytes(b"changed model")
            with self.assertRaisesRegex(RuntimeError, "integrity"):
                _load_bundle(directory)

    @patch("ml.mri.fusion_inference.predict_fusion")
    def test_fusion_route_passes_mmse_and_preparation_context_to_new_adapter(self, predict):
        predict.return_value = {"predicted_class": "Dementia"}
        result = _predict_with_timeout("/tmp/scan.nii", {
            "MMSE": 20, "sex": 2, "input_mode": "fusion_model", "original_filename": "scan.nii",
            "scan_input_mode": "uploaded", "provenance": "metadata, not a feature",
        }, input_mode="fusion_model")
        self.assertEqual(result["predicted_class"], "Dementia")
        self.assertEqual(predict.call_args.kwargs["clinical"], {"MMSE": 20, "sex": 2})
        self.assertEqual(predict.call_args.kwargs["original_filename"], "scan.nii")
        self.assertFalse(predict.call_args.kwargs["demo_fixture"])


class FusionPreprocessingTests(SimpleTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.processed = self.root / "processed"
        self.scan = self.processed / "Non_Demented/session.nii.gz"
        self.scan.parent.mkdir(parents=True)
        volume = np.zeros((128, 128, 128), dtype=np.float32)
        volume[50:52, 50:52, 50:52] = np.array([-1, 1]*4, dtype=np.float32).reshape(2, 2, 2)
        nib.save(nib.Nifti1Image(volume, np.diag([1.5, 1.5, 1.5, 1])), self.scan)
        self.manifest = self.root / "split.csv"
        self.manifest.write_text("relative_path\nNon_Demented/session.nii.gz\n")
        self.sidecar = self.processed / ".metadata/Non_Demented/session.json"
        self.sidecar.parent.mkdir(parents=True)
        self.meta = {"pipeline_version": "phase1b-manifest-v2-bbox-crop",
                     "configuration_fingerprint": PREPROCESSING_FINGERPRINT, "qc_status": "PASS",
                     "mask_retention": {"removed_mask_voxel_count": 0}}
        self.sidecar.write_text(json.dumps(self.meta))

    def reference(self, source=None, **kwargs):
        return _verified_reference(source or self.scan, processed_dir=self.processed, split_manifest=self.manifest,
                                   original_filename="session.nii.gz", demo_fixture=False, **kwargs)

    def test_verified_identical_research_upload_is_reused_without_reprocessing(self):
        source = self.root / "renamed-upload.nii.gz"
        source.write_bytes(self.scan.read_bytes())
        path, qc = self.reference(source)
        self.assertEqual(path, source)
        self.assertEqual(qc["preprocessing"], "verified-research-128")
        self.assertFalse(qc["replaced_legacy_demo_with_matching_128"])

    def test_shape_or_filename_alone_cannot_claim_research_preprocessing(self):
        source = self.root / "session.nii.gz"
        volume = np.zeros((128, 128, 128), dtype=np.float32)
        volume[40:42, 40:42, 40:42] = np.array([-1, 1]*4, dtype=np.float32).reshape(2, 2, 2)
        nib.save(nib.Nifti1Image(volume, np.diag([1.5, 1.5, 1.5, 1])), source)
        self.assertIsNone(self.reference(source))
        with self.assertRaisesRegex(ValueError, "no verified research provenance"):
            prepare_fusion_scan(source, processed_dir=self.processed, split_manifest=self.manifest,
                                work_dir=self.root / "work", preprocessing_python="/unused/python")

    def test_failed_brain_retention_cannot_reuse_a_scan(self):
        self.meta["mask_retention"]["removed_mask_voxel_count"] = 10
        self.sidecar.write_text(json.dumps(self.meta))
        with self.assertRaisesRegex(ValueError, "brain-retention"):
            self.reference()

    def test_trusted_legacy_demo_uses_existing_128_counterpart_not_resizing(self):
        legacy = self.root / "legacy/session.nii.gz"
        legacy.parent.mkdir()
        nib.save(nib.Nifti1Image(np.ones((96, 96, 96)), np.eye(4)), legacy)
        path, qc = _verified_reference(legacy, processed_dir=self.processed, split_manifest=self.manifest,
                                       original_filename=legacy.name, demo_fixture=True)
        self.assertEqual(path, self.scan)
        self.assertTrue(qc["replaced_legacy_demo_with_matching_128"])


@override_settings(MRI_FUSION_ENABLED=True, MRI_DEMO_ENABLED=False)
class FusionWebIntegrationTests(TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        override = override_settings(MEDIA_ROOT=Path(self.directory.name))
        override.enable()
        self.addCleanup(override.disable)
        self.doctor = make_doctor("fusion-doctor@example.com")
        self.patient = make_patient(self.doctor, "Fusion synthetic patient")
        self.client.force_login(self.doctor)

    def upload(self):
        return self.client.post(reverse("screening_mri"), {
            "patient": self.patient.pk, "scan_reference": "FUSION-001", "scan_file": nifti_upload(),
            "MMSE": "22", "sex": "female", "inference_pipeline": "legacy",
        })

    def test_new_upload_always_queues_fusion_with_mmse_and_frozen_identity(self):
        response = self.upload()
        self.assertEqual(response.status_code, 302)
        case = MRICase.objects.get(scan_reference="FUSION-001")
        self.assertEqual(case.clinical_data["input_mode"], "fusion_model")
        self.assertEqual(case.clinical_data["MMSE"], 22)
        self.assertEqual(case.clinical_data["sex"], 2)
        self.assertEqual(case.model_run.model_name, MODEL_NAME)
        self.assertEqual(case.model_run.model_version, MODEL_VERSION)
        self.assertEqual(case.model_run.pipeline_version, PIPELINE_VERSION)
        self.assertTrue(case.model_run.input_snapshot["mmse_included"])
        self.assertEqual(case.model_run.input_snapshot["fusion_sha256"], FUSION_SHA256)
        self.assertEqual(case.clinical_data["fusion_version"], MODEL_VERSION)
        self.assertEqual(case.inference_job.status, InferenceJob.Status.QUEUED)
        self.assertEqual(case.model_run.patient_review_status, ModelRun.PatientReviewStatus.PENDING)

    def test_worker_persists_fusion_result_and_qc_without_releasing_to_patient(self):
        self.upload()
        case = MRICase.objects.get(scan_reference="FUSION-001")
        prediction = {
            "predicted_class": "Early_Impairment", "probabilities": {"Non_Demented": .2, "Early_Impairment": .6, "Dementia": .2},
            "model_name": MODEL_NAME, "model_version": MODEL_VERSION, "pipeline": PIPELINE_VERSION,
            "checkpoint_sha256": "r4-sha", "fusion_sha256": ARTIFACTS["mri_clinical_mmse_model.ubj"],
            "transform_sha256": ARTIFACTS["mri_clinical_mmse_transform.json"],
            "clinical_features_consumed": True, "mmse_included": True,
            "clinical_observed": ["MMSE", "sex"], "clinical_missing": ["apoe"],
            "quality_control": {"qc_status": "PASS", "preprocessing": "verified-research-128"},
        }
        with patch("core.ml.mri_predictor._predict_with_timeout", return_value=prediction) as predict:
            self.assertTrue(process_job(case.inference_job.pk))
        self.assertEqual(predict.call_args.args[1]["MMSE"], 22)
        case.refresh_from_db()
        run = case.model_run
        self.assertEqual(case.status, MRICase.Status.COMPLETE)
        self.assertEqual(case.assessment_level, "early_impairment")
        self.assertEqual(run.quality_control["qc_status"], "PASS")
        self.assertTrue(run.output_payload["mmse_included"])
        self.assertEqual(run.output_payload["pipeline"], PIPELINE_VERSION)
        self.assertEqual(run.patient_review_status, ModelRun.PatientReviewStatus.PENDING)
        response = self.client.get(reverse("mri_case_detail", args=[case.pk]))
        self.assertContains(response, "Class probabilities")
        self.assertContains(response, "MRI review report")
        self.assertNotContains(response, "does not consume the clinical fields")
        self.assertNotContains(response, "original_filename</td>")

    def test_page_keeps_mmse_editable_without_model_explanation_or_demo_picker(self):
        response = self.client.get(reverse("screening_mri"))
        self.assertContains(response, "Upload a scan")
        self.assertContains(response, 'name="MMSE"')
        self.assertNotContains(response, "Inference pipeline")
        self.assertNotContains(response, "Demo scan (optional)")
        self.assertNotContains(response, "Combines the MRI scan with clinical inputs")

    def test_invalid_mmse_never_queues_a_case(self):
        form = MRICaseForm(data={"patient": self.patient.pk, "scan_reference": "INVALID", "MMSE": "31"},
                           files={"scan_file": nifti_upload()}, user=self.doctor)
        self.assertFalse(form.is_valid())
        self.assertIn("MMSE", form.errors)
