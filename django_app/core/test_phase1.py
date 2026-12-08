import datetime
import json
import os
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core import mail
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from ml.artifacts import REPO_ROOT, ArtifactIntegrityError, verify_artifact
from ml.voice.config import VOICE_ENSEMBLE_PATH
from ml.voice.ensemble import VoiceEnsemble

from .forms import AppointmentForm, MRICaseForm, VoiceOnlyTestForm
from .models import Appointment, InferenceJob, MRICase
from .services.jobs import claim_next_job, enqueue_mri_prediction, process_job, recover_stale_jobs
from .test_factories import make_doctor, make_patient, make_user

User = get_user_model()


def nifti_upload(name="scan.nii"):
    payload = bytearray(352)
    struct.pack_into("<I", payload, 0, 348)
    return SimpleUploadedFile(name, bytes(payload), content_type="application/octet-stream")


class AuthenticationHardeningTests(TestCase):
    password = "NeuroPass!2026x"

    def setUp(self):
        self.user = make_user("patient@example.com", self.password)

    def test_external_login_redirect_is_rejected(self):
        response = self.client.post(
            reverse("login"),
            {"username": self.user.email, "password": self.password, "next": "https://evil.example/steal"},
        )
        self.assertRedirects(response, reverse("patient_dashboard"))

    def test_local_login_redirect_is_honored(self):
        response = self.client.post(
            reverse("login"),
            {"username": self.user.email, "password": self.password, "next": reverse("wellness")},
        )
        self.assertRedirects(response, reverse("wellness"))

    def test_logout_requires_post(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("logout")).status_code, 405)
        self.assertRedirects(self.client.post(reverse("logout")), reverse("home"))

    def test_password_reset_sends_link_without_account_disclosure(self):
        known = self.client.post(reverse("password_reset"), {"email": self.user.email})
        unknown = self.client.post(reverse("password_reset"), {"email": "unknown@example.com"})
        self.assertRedirects(known, reverse("password_reset_done"))
        self.assertRedirects(unknown, reverse("password_reset_done"))
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn("password-reset", mail.outbox[0].body)

    def test_security_headers_are_present(self):
        response = self.client.get(reverse("home"))
        self.assertEqual(response["X-Frame-Options"], "DENY")
        self.assertIn("default-src 'self'", response["Content-Security-Policy"])
        self.assertEqual(response["Permissions-Policy"], "camera=(), geolocation=(), microphone=(self)")
        self.assertTrue(response["X-Request-ID"])

    def test_unapproved_doctor_is_denied_clinical_pages(self):
        doctor = make_doctor("pending-doctor@example.com", approved=False)
        self.client.force_login(doctor)
        self.assertEqual(self.client.get(reverse("patient_list")).status_code, 403)


class ClinicalFormTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("doctor@example.com")
        self.other_doctor = make_doctor("other-doctor@example.com")
        self.patient = make_patient(self.doctor, "Own Patient")
        self.other_patient = make_patient(self.other_doctor, "Other Patient")

    def test_appointment_rejects_past_date(self):
        form = AppointmentForm(
            data={
                "patient_name": "Patient",
                "email": "patient@example.com",
                "appointment_date": timezone.localdate() - datetime.timedelta(days=1),
                "time_window": Appointment.TimeWindow.MORNING,
            }
        )
        self.assertFalse(form.is_valid())
        self.assertIn("appointment_date", form.errors)

    def test_doctor_voice_form_requires_own_patient(self):
        missing = VoiceOnlyTestForm(
            data={"mmse": 20, "age": 68, "gender": "1"},
            files={"voice_sample": SimpleUploadedFile("voice.wav", b"audio")},
            user=self.doctor,
        )
        other = VoiceOnlyTestForm(
            data={"patient": self.other_patient.pk, "mmse": 20, "age": 68, "gender": "1"},
            files={"voice_sample": SimpleUploadedFile("voice.wav", b"audio")},
            user=self.doctor,
        )
        own = VoiceOnlyTestForm(
            data={"patient": self.patient.pk, "mmse": 20, "age": 68, "gender": "1"},
            files={"voice_sample": SimpleUploadedFile("voice.wav", b"audio")},
            user=self.doctor,
        )
        self.assertFalse(missing.is_valid())
        self.assertFalse(other.is_valid())
        self.assertTrue(own.is_valid(), own.errors)

    def test_doctor_mri_form_rejects_another_doctors_patient(self):
        data = {
            "patient": self.other_patient.pk,
            "scan_reference": "FORM-001",
            "scan_date": timezone.localdate(),
        }
        form = MRICaseForm(data=data, files={"scan_file": nifti_upload()}, user=self.doctor)
        self.assertFalse(form.is_valid())
        self.assertIn("patient", form.errors)

    def test_mri_form_rejects_invalid_header(self):
        form = MRICaseForm(
            data={"patient": self.patient.pk, "scan_reference": "FORM-002", "scan_date": timezone.localdate()},
            files={"scan_file": SimpleUploadedFile("scan.nii", b"not nifti")},
            user=self.doctor,
        )
        self.assertFalse(form.is_valid())
        self.assertIn("scan_file", form.errors)


class ProtectedMediaTests(TestCase):
    def setUp(self):
        self.media = tempfile.TemporaryDirectory()
        self.settings_override = override_settings(MEDIA_ROOT=Path(self.media.name))
        self.settings_override.enable()
        self.owner = make_doctor("owner@example.com")
        self.other = make_doctor("other@example.com")
        self.patient_user = make_user("linked-patient@example.com")
        self.patient = make_patient(
            self.owner,
            "Linked MRI patient",
            user=self.patient_user,
        )
        self.case = MRICase.objects.create(
            user=self.owner,
            patient=self.patient,
            scan_reference="PRIVATE-001",
            scan_date=timezone.localdate(),
            scan_file=nifti_upload(),
        )

    def tearDown(self):
        self.settings_override.disable()
        self.media.cleanup()

    def test_assigned_clinician_can_download_but_others_cannot(self):
        self.client.force_login(self.owner)
        allowed = self.client.get(self.case.scan_file.url)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed["Cache-Control"], "private, no-store")
        self.assertEqual(b"".join(allowed.streaming_content), bytes(nifti_upload().read()))

        self.client.force_login(self.other)
        self.assertEqual(self.client.get(self.case.scan_file.url).status_code, 404)

        self.client.force_login(self.patient_user)
        self.assertEqual(self.client.get(self.case.scan_file.url).status_code, 403)

    def test_anonymous_download_redirects_to_login(self):
        response = self.client.get(self.case.scan_file.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)


class AppointmentIntegrityTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("schedule@example.com")
        self.other_doctor = make_doctor("other-schedule@example.com")
        self.appointment = Appointment.objects.create(
            doctor=self.doctor,
            patient_name="Scheduled Patient",
            email="patient@example.com",
            appointment_date=timezone.localdate() + datetime.timedelta(days=1),
            time_window=Appointment.TimeWindow.MORNING,
        )

    def test_active_slot_uniqueness_is_database_enforced(self):
        with self.assertRaises(IntegrityError), transaction.atomic():
            Appointment.objects.create(
                doctor=self.doctor,
                patient_name="Conflicting Patient",
                email="conflict@example.com",
                appointment_date=self.appointment.appointment_date,
                time_window=self.appointment.time_window,
            )

    def test_only_assigned_doctor_can_update_status(self):
        self.client.force_login(self.other_doctor)
        url = reverse("appointment_status_update", args=[self.appointment.pk])
        self.assertEqual(self.client.post(url, {"status": Appointment.Status.CONFIRMED}).status_code, 404)
        self.client.force_login(self.doctor)
        self.assertRedirects(
            self.client.post(url, {"status": Appointment.Status.CONFIRMED}),
            reverse("doctor_schedule"),
        )
        self.appointment.refresh_from_db()
        self.assertEqual(self.appointment.status, Appointment.Status.CONFIRMED)

    def test_same_name_legacy_appointment_does_not_leak_into_patient_record(self):
        patient = make_patient(self.doctor, self.appointment.patient_name)
        legacy = Appointment.objects.create(
            doctor=self.doctor,
            patient_name=patient.full_name,
            email="legacy@example.com",
            appointment_date=timezone.localdate() + datetime.timedelta(days=2),
            time_window=Appointment.TimeWindow.AFTERNOON,
        )
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("patient_detail", args=[patient.pk]))
        self.assertNotIn(legacy, response.context["appointments"])


class MemoryAndGamesRegressionTests(TestCase):
    def setUp(self):
        self.user = make_doctor("memory-games@example.com")
        self.client.force_login(self.user)

    def test_memory_assistant_loads_operational_workspace_styles_and_forms(self):
        self.assertEqual(self.client.get("/memory-assistant/").status_code, 404)
        self.assertEqual(self.client.get(reverse("reminders")).status_code, 200)
        self.assertEqual(self.client.get(reverse("appointments")).status_code, 200)
        self.assertEqual(self.client.get(reverse("games")).status_code, 200)

    def test_screening_page_uses_compact_workspace_hooks(self):
        response = self.client.get(reverse("xgboost_screening"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'class="nf-screening-page"')
        self.assertContains(response, 'id="wizard-container"')
        self.assertContains(response, 'id="input-container"')

    def test_voice_upload_is_retained_when_prediction_returns_an_error(self):
        data = {
            "age": 68,
            "gender": "1",
            "mmse": 24,
            "transcript": "word " * 25,
        }
        with tempfile.TemporaryDirectory() as media_dir, override_settings(MEDIA_ROOT=Path(media_dir)):
            upload = SimpleUploadedFile("recording.wav", b"fake wav bytes", content_type="audio/wav")
            response = self.client.post(reverse("voice_test"), {**data, "voice_sample": upload})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.context["voice_draft_available"])
            retry = self.client.post(reverse("voice_test"), data)
            self.assertEqual(retry.status_code, 200)
            self.assertTrue(retry.context["voice_draft_available"])

    def test_doctor_dashboard_does_not_show_patient_encouragement(self):
        doctor = make_doctor("clinical-dashboard@example.com")
        self.client.force_login(doctor)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Clinical workspace")
        self.assertContains(response, reverse("screening_voice"))
        self.assertEqual(response.context["daily_message"], "")

    def test_word_recall_request_starts_word_recall_not_number_sequence(self):
        response = self.client.get(reverse("game_play") + "?game=word_recall")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "data-word-form")
        self.assertNotContains(response, "data-sequence-form")

    def test_each_game_route_renders_its_playable_contract(self):
        expected_hooks = {
            "matching": "data-match-grid",
            "sequence": "data-sequence-form",
            "word_recall": "data-word-form",
        }
        for slug, hook in expected_hooks.items():
            with self.subTest(game=slug):
                response = self.client.get(reverse("game_play"), {"game": slug})
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, hook)
                self.assertContains(response, "core/js/dashboard_games.js")
                self.assertContains(response, "data-save-status")

    def test_unknown_game_returns_not_found_instead_of_blank_page(self):
        response = self.client.get(reverse("game_play"), {"game": "unknown"})
        self.assertEqual(response.status_code, 404)

    def test_game_runtime_uses_eight_ascii_safe_symbols(self):
        script = (REPO_ROOT / "django_app/static/core/js/dashboard_games.js").read_text(encoding="utf-8")
        self.assertIn('const symbols = [', script)
        self.assertEqual(script.count('id: "'), 8)
        self.assertNotIn("â", script)


class InferenceJobTests(TestCase):
    def setUp(self):
        self.user = make_user("worker@example.com")
        self.case = MRICase.objects.create(
            user=self.user,
            scan_reference="JOB-001",
            scan_date=timezone.localdate(),
            scan_file="mri_scans/synthetic-job-input.nii",
            status=MRICase.Status.PROCESSING,
        )

    def test_worker_claims_and_completes_durable_job(self):
        enqueue_mri_prediction(self.case)
        job = claim_next_job()
        self.assertEqual(job.status, InferenceJob.Status.RUNNING)
        self.assertEqual(job.attempts, 1)

        def complete(case_id, _scan_path, _clinical):
            MRICase.objects.filter(pk=case_id).update(status=MRICase.Status.COMPLETE)

        with patch("core.services.jobs.run_prediction_and_save", side_effect=complete):
            self.assertTrue(process_job(job.pk))
        job.refresh_from_db()
        self.assertEqual(job.status, InferenceJob.Status.SUCCEEDED)

    def test_stale_job_is_requeued(self):
        job = enqueue_mri_prediction(self.case)
        job.status = InferenceJob.Status.RUNNING
        job.attempts = 1
        job.started_at = timezone.now() - datetime.timedelta(minutes=30)
        job.save()
        self.assertEqual(recover_stale_jobs(max_age_minutes=20), 1)
        job.refresh_from_db()
        self.assertEqual(job.status, InferenceJob.Status.QUEUED)
        self.assertEqual(job.error_code, "WORKER_INTERRUPTED")


class ArtifactIntegrityTests(SimpleTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPO_ROOT)
        self.directory = Path(self.temp.name)
        self.artifact = self.directory / "model.pkl"
        self.artifact.write_bytes(b"known model bytes")
        import hashlib

        key = self.artifact.relative_to(REPO_ROOT).as_posix()
        self.manifest = self.directory / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "artifacts": {
                        key: {
                            "size": self.artifact.stat().st_size,
                            "sha256": hashlib.sha256(self.artifact.read_bytes()).hexdigest(),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        self.environment = patch.dict(os.environ, {"MODEL_MANIFEST_PATH": str(self.manifest)})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temp.cleanup()

    def test_registered_artifact_verifies(self):
        self.assertTrue(verify_artifact(self.artifact))

    def test_modified_artifact_fails_closed(self):
        self.artifact.write_bytes(b"tampered")
        with self.assertRaises(ArtifactIntegrityError):
            verify_artifact(self.artifact)

    def test_runtime_version_mismatch_fails_closed(self):
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        record = next(iter(payload["artifacts"].values()))
        record["runtime"] = {"Django": "0.0-invalid"}
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ArtifactIntegrityError):
            verify_artifact(self.artifact)


class VoiceArtifactSmokeTests(SimpleTestCase):
    def test_native_voice_bundle_loads_and_predicts(self):
        if not VOICE_ENSEMBLE_PATH.is_file():
            self.skipTest("External voice model bundle is not installed.")
        ensemble = VoiceEnsemble.load(VOICE_ENSEMBLE_PATH)
        features = {name: stats["median"] for name, stats in ensemble.feature_ranges.items()}
        result = ensemble.predict(features)
        self.assertEqual(set(ensemble.provider_models), {"aliyun", "tencent", "xunfei"})
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 100)
