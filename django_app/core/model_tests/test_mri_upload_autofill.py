import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from ml.artifacts import REPO_ROOT
from mindful_curator.settings.base import resolve_clinical_csv_path

from ..forms import MRICaseForm
from ..models import ClinicalFeatureSnapshot, InferenceJob, ModelRun, MRICase
from ..services.mri_clinical_csv import CLINICAL_FIELDS, RESEARCH_COLUMN_MAP, lookup_scan_clinical
from ..test_factories import make_doctor, make_patient, make_user
from ..test_phase1 import nifti_upload


class MRIUploadAutofillTests(TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.csv_path = Path(self.directory.name) / "clinical.csv"
        override = override_settings(MRI_CLINICAL_CSV_PATH=self.csv_path,
            MEDIA_ROOT=Path(self.directory.name) / "media", MRI_DEMO_ENABLED=True,
            MRI_DEMO_FIXTURE_DIR=Path(self.directory.name))
        override.enable()
        self.addCleanup(override.disable)
        self.doctor = make_doctor("autofill@example.com")
        self.patient = make_patient(self.doctor, "Synthetic MRI patient")
        self.client.force_login(self.doctor)
        self.row = {"filename": "SYNTHETIC-A_MR_d0001.nii.gz", "sex": "2", "MMSE": "30",
            "apoe": "0", "daddem": "5", "momdem": "0", "tma": "NaN", "target_class": "2"}
        self.write_rows([self.row])

    def write_rows(self, rows):
        with self.csv_path.open("w", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=["filename", *CLINICAL_FIELDS, "target_class"])
            writer.writeheader()
            writer.writerows(rows)

    def form(self, **values):
        return MRICaseForm(data={"patient": self.patient.pk, "scan_reference": "AUTO-001", **values},
            files={"scan_file": nifti_upload()}, user=self.doctor)

    def test_exact_session_match_encodings_and_no_target_leakage(self):
        result = lookup_scan_clinical("SYNTHETIC-A_MR_d0001.nii")
        self.assertTrue(result["matched"])
        self.assertEqual(set(result["fields"]), set(CLINICAL_FIELDS))
        self.assertEqual(result["fields"]["sex"], "female")
        self.assertEqual(result["fields"]["daddem"], "5")
        self.assertEqual(result["fields"]["momdem"], "0")
        self.assertIsNone(result["fields"]["apoe"])
        self.assertIsNone(result["fields"]["tma"])

    def test_no_subject_only_or_ambiguous_matching(self):
        self.assertFalse(lookup_scan_clinical("SYNTHETIC-A_MR_d0002.nii")["matched"])
        self.write_rows([self.row, self.row])
        self.assertFalse(lookup_scan_clinical(self.row["filename"])["matched"])

    def test_current_research_manifest_schema_maps_into_web_form_fields(self):
        # Every identifier and value here is invented for the test; none comes from real participants.
        row = {
            "relative_path": "Invented_Group/SYNTHETIC-B_MR_d0003.nii.gz",
            "sex": "1",
            "age_at_visit": "71.0",
            "education_years": "11",
            "apoe": "33",
            "mmse": "21",
            "animal_fluency": "12",
            "trail_making_a": "13",
            "trail_making_b": "14",
            "vegetable_fluency": "15",
            "digit_symbol": "16",
            "associative_memory": "1.5",
            "mental_control": "3",
            "depression": "0",
        }
        with self.csv_path.open("w", newline="") as source:
            writer = csv.DictWriter(
                source,
                fieldnames=["relative_path", *dict.fromkeys(RESEARCH_COLUMN_MAP.values())],
            )
            writer.writeheader()
            writer.writerow(row)

        result = lookup_scan_clinical("SYNTHETIC-B_MR_d0003.nii.gz")

        self.assertTrue(result["matched"])
        self.assertEqual(result["fields"]["sex"], "male")
        self.assertEqual(result["fields"]["MMSE"], 21.0)
        self.assertEqual(result["fields"]["ANIMALS"], 12.0)
        self.assertEqual(result["fields"]["tmb"], 14.0)

    def test_endpoint_access_and_path_validation(self):
        url = reverse("mri_scan_clinical_context")
        response = self.client.get(url, {"filename": self.row["filename"]})
        self.assertTrue(response.json()["matched"])
        self.assertEqual(response["Cache-Control"], "no-store")
        self.assertEqual(self.client.get(url, {"filename": "../scan.nii"}).status_code, 400)
        self.client.logout()
        self.assertEqual(self.client.get(url).status_code, 302)
        self.client.force_login(make_user("autofill-patient@example.com"))
        self.assertEqual(self.client.get(url).status_code, 403)

    def test_missing_csv_allows_manual_entry(self):
        with override_settings(MRI_CLINICAL_CSV_PATH=Path(self.directory.name) / "missing.csv"):
            response = self.client.get(reverse("mri_scan_clinical_context"), {"filename": "scan.nii"})
        self.assertEqual(response.status_code, 503)
        self.assertTrue(self.form(MMSE="24").is_valid())

    def test_date_not_required_and_upload_overrides_demo(self):
        (Path(self.directory.name) / "fixture.nii.gz").touch()
        form = self.form(patient_demo_fixture="on", demo_fixture="fixture.nii.gz")
        self.assertTrue(form.is_valid(), form.errors)
        self.assertNotIn("scan_date", form.fields)
        self.assertFalse(form.cleaned_data["patient_demo_fixture"])
        self.assertEqual(form.cleaned_data["demo_fixture"], "")
        self.assertEqual(form.save(commit=False).scan_date, timezone.localdate())

    def test_clinician_can_override_and_clear_values(self):
        ClinicalFeatureSnapshot.objects.create(patient=self.patient, recorded_date=timezone.localdate(),
            source="clinician", values={"MMSE": 30, "tma": 22, "sex": "female"})
        form = self.form(MMSE="25", tma="", sex="unknown", daddem="5", momdem="0")
        self.assertTrue(form.is_valid(), form.errors)
        data = form.clinical_data()
        self.assertEqual(data["MMSE"], 25)
        self.assertNotIn("tma", data)
        self.assertNotIn("sex", data)
        self.assertEqual(data["daddem"], 5)
        self.assertEqual(data["momdem"], 0)

    @patch("core.views.enqueue_mri_prediction")
    def test_http_upload_without_date_queues_real_file(self, enqueue):
        response = self.client.post(reverse("screening_mri"), {
            "patient": self.patient.pk, "scan_reference": "HTTP-001", "scan_file": nifti_upload(),
            "patient_demo_fixture": "on", "MMSE": "25", "sex": "female"})
        self.assertEqual(response.status_code, 302)
        case = MRICase.objects.get(scan_reference="HTTP-001")
        self.assertEqual(case.scan_date, timezone.localdate())
        self.assertEqual({k: v for k, v in case.clinical_data.items() if k in {"MMSE", "sex"}},
                         {"MMSE": 25.0, "sex": 2.0})
        self.assertEqual(case.clinical_data["input_mode"], "fusion_model")
        self.assertNotIn("/demo/", case.scan_file.name)
        self.assertTrue(Path(case.scan_file.path).is_file())
        enqueue.assert_called_once()

    def test_every_new_upload_uses_the_binary_fusion_pipeline(self):
        form = self.form(inference_pipeline="legacy")
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data["inference_pipeline"], MRICaseForm.PIPELINE_FUSION)

    def test_synthetic_upload_creates_job_without_running_inference(self):
        with patch("core.services.jobs.run_prediction_and_save") as predict:
            response = self.client.post(reverse("screening_mri"), {
                "patient": self.patient.pk,
                "scan_reference": "SYNTHETIC-JOB-001",
                "scan_file": nifti_upload(),
            })
        self.assertEqual(response.status_code, 302)
        case = MRICase.objects.get(scan_reference="SYNTHETIC-JOB-001")
        self.assertEqual(case.patient, self.patient)
        self.assertTrue(Path(case.scan_file.path).is_file())
        self.assertEqual(case.inference_job.status, InferenceJob.Status.QUEUED)
        self.assertEqual(case.inference_job.attempts, 0)
        self.assertEqual(case.model_run.status, ModelRun.Status.QUEUED)
        predict.assert_not_called()

    @patch("core.views.enqueue_mri_prediction")
    def test_reusing_scan_reference_shows_form_error_without_another_job(self, enqueue):
        MRICase.objects.create(
            scan_reference="ALREADY-USED",
            scan_date=timezone.localdate(),
            scan_file="mri_scans/existing.nii.gz",
            user=self.doctor,
            patient=self.patient,
        )
        response = self.client.post(reverse("screening_mri"), {
            "patient": self.patient.pk,
            "scan_reference": "ALREADY-USED",
            "scan_file": nifti_upload(),
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn("scan_reference", response.context["mri_form"].errors)
        self.assertEqual(MRICase.objects.filter(scan_reference="ALREADY-USED").count(), 1)
        self.assertFalse(InferenceJob.objects.exists())
        enqueue.assert_not_called()

    def test_invalid_synthetic_upload_never_creates_a_job(self):
        for filename, data in [("invalid.nii", b"not a nifti"), ("invalid.nii.gz", b"not gzip")]:
            with self.subTest(filename=filename):
                response = self.client.post(reverse("screening_mri"), {
                    "patient": self.patient.pk,
                    "scan_reference": filename,
                    "scan_file": SimpleUploadedFile(filename, data),
                })
                self.assertEqual(response.status_code, 200)
                self.assertIn("scan_file", response.context["mri_form"].errors)
                self.assertFalse(MRICase.objects.filter(scan_reference=filename).exists())
        self.assertEqual(InferenceJob.objects.count(), 0)
        self.assertEqual(ModelRun.objects.count(), 0)

    def test_page_has_csv_lookup_and_no_date_input(self):
        response = self.client.get(reverse("screening_mri"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'data-scan-clinical-url=')
        self.assertContains(response, 'enctype="multipart/form-data"')
        self.assertNotContains(response, 'name="scan_date"')
        self.assertNotContains(response, "Inference pipeline")
        self.assertNotContains(response, "Research ResNet34 R4")


# Which CSV feeds clinical auto-fill. Synthetic temporary folders only: no private files, no .env.
RESEARCH_MANIFEST = "data/processed/fusion/mri_clinical_fusion_manifest.csv"
LOCAL_SETTINGS = REPO_ROOT / "django_app/mindful_curator/settings/local.py"


class ClinicalCsvPathOrderTests(SimpleTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_default_is_the_local_research_manifest(self):
        self.assertEqual(resolve_clinical_csv_path("", self.root), self.root / RESEARCH_MANIFEST)

    def test_root_aligned_csv_is_used_when_the_file_exists(self):
        (self.root / "aligned_clinical_features.csv").write_text("filename\n")
        self.assertEqual(resolve_clinical_csv_path("", self.root), self.root / "aligned_clinical_features.csv")

    def test_explicit_path_wins_over_every_fallback(self):
        (self.root / "aligned_clinical_features.csv").write_text("filename\n")
        private = self.root / "private" / "cohort.csv"
        self.assertEqual(resolve_clinical_csv_path(str(private), self.root), private)

    def test_blank_or_whitespace_value_counts_as_unset(self):
        for blank in ("", "   ", None):
            self.assertEqual(resolve_clinical_csv_path(blank, self.root), self.root / RESEARCH_MANIFEST)

    def test_explicit_path_is_trimmed(self):
        self.assertEqual(resolve_clinical_csv_path("  /srv/private.csv  ", self.root), Path("/srv/private.csv"))


class LocalSettingsTests(SimpleTestCase):
    def test_local_settings_do_not_depend_on_the_old_model_symlink(self):
        source = LOCAL_SETTINGS.read_text(encoding="utf-8")
        self.assertNotIn("final_models", source)
        self.assertNotIn("cohort.csv", source)
