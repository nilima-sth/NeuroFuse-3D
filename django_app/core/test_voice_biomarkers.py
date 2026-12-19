"""Synthetic audio only; permission, persistence and deterministic-summary checks."""

import io
import json
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .models import AuditEvent, VoiceBiomarkerAssessment
from .services.voice_biomarkers import (
    COOKIE_JAR_PROMPT_ID, MAX_BYTES, SYNTHETIC_DEMO_PROMPT_ID,
    clinician_explanation, comparison_summary,
)
from .test_factories import make_doctor, make_patient, make_user
from .voice_biomarker_forms import VoiceBiomarkerForm


def recording(seconds=6, amplitude=.1, channels=1, rate=8000, name="synthetic.wav"):
    samples = np.sin(np.arange(int(rate * seconds)) * .1) * amplitude
    # Known internal half-second low-energy interval.
    samples[rate:rate + rate // 2] = 0
    if channels == 2:
        samples = np.repeat(samples[:, None], 2, axis=1)
    stream = io.BytesIO()
    with wave.open(stream, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((samples * 32767).astype("<i2").tobytes())
    return SimpleUploadedFile(name, stream.getvalue(), content_type="audio/wav")


def data(**kwargs):
    return {"language": "en", "picture_confirmed": True, "single_speaker_confirmed": True,
            "consent_confirmed": True, **kwargs}


class VoiceBiomarkerFormTests(SimpleTestCase):
    def test_valid_upload_measures_known_synthetic_interval(self):
        form = VoiceBiomarkerForm(data=data(transcript="one two three"), files={"recording": recording()})
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.measurements["word_count"], 3)
        self.assertEqual(form.measurements["words_per_minute"], 30)
        self.assertEqual(form.measurements["internal_low_energy_intervals"], 1)
        self.assertAlmostEqual(form.measurements["longest_internal_low_energy_seconds"], .5)
        self.assertEqual(form.quality_flags, [])

    def test_invalid_format_duration_rate_and_channels(self):
        cases = [SimpleUploadedFile("bad.wav", b"not audio"), recording(name="fake.mp3"),
                 recording(seconds=1), recording(seconds=181), recording(channels=2), recording(rate=4000)]
        for upload in cases:
            with self.subTest(name=upload.name):
                form = VoiceBiomarkerForm(data=data(), files={"recording": upload})
                self.assertFalse(form.is_valid())
                self.assertIn("recording", form.errors)

    def test_oversize_rejected_before_decode(self):
        upload = recording()
        upload.size = MAX_BYTES + 1
        form = VoiceBiomarkerForm(data=data(), files={"recording": upload})
        self.assertFalse(form.is_valid())

    def test_consent_single_speaker_and_language_validation(self):
        for payload in [data(consent_confirmed=False), data(single_speaker_confirmed=False),
                        data(picture_confirmed=False),
                        data(language="ne", transcript="English words")]:
            form = VoiceBiomarkerForm(data=payload, files={"recording": recording()})
            self.assertFalse(form.is_valid())

    def test_nepali_audio_without_transcript_has_no_word_rate(self):
        form = VoiceBiomarkerForm(data=data(language="ne"), files={"recording": recording()})
        self.assertTrue(form.is_valid(), form.errors)
        self.assertIsNone(form.measurements["words_per_minute"])

    def test_silence_is_flagged_and_measurements_finite(self):
        form = VoiceBiomarkerForm(data=data(), files={"recording": recording(amplitude=0)})
        self.assertTrue(form.is_valid(), form.errors)
        self.assertTrue(form.quality_flags)
        json.dumps(form.measurements, allow_nan=False)


@override_settings(VOICE_SCREENING_ENABLED=False)
class VoiceBiomarkerAccessTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("biomarker-doctor@example.com")
        self.other = make_doctor("biomarker-other@example.com")
        self.patient = make_patient(self.doctor, "Synthetic Patient")
        self.url = reverse("voice_biomarker_assessments", args=[self.patient.pk])

    def test_anonymous_patient_pending_and_other_clinician_access(self):
        self.assertEqual(self.client.get(self.url).status_code, 302)
        for user, expected in [(make_user("biomarker-patient@example.com"), 403),
                               (make_doctor("biomarker-pending@example.com", approved=False), 403),
                               (self.other, 404)]:
            self.client.force_login(user)
            for method in (self.client.get, self.client.post):
                self.assertEqual(method(self.url).status_code, expected)
        self.assertFalse(VoiceBiomarkerAssessment.objects.exists())

    def test_page_and_patient_link_work_while_legacy_voice_stays_disabled(self):
        self.client.force_login(self.doctor)
        response = self.client.get(self.url)
        self.assertContains(response, "Speech measurements")
        self.assertContains(response, "Why look at a short speech sample?")
        self.assertContains(response, "feasibility study, not a trained clinical classifier")
        self.assertContains(response, "core/images/cookie_jar.jpg")
        self.assertContains(response, "I confirm this recording describes the Cookie Jar picture")
        self.assertIn("no-store", response["Cache-Control"])
        patient = self.client.get(reverse("patient_detail", args=[self.patient.pk]))
        self.assertContains(patient, self.url)
        self.assertEqual(self.client.get(reverse("voice_test")).status_code, 302)

    def test_save_contains_metrics_and_audit_but_no_raw_content_or_model_run(self):
        self.client.force_login(self.doctor)
        with tempfile.TemporaryDirectory() as directory, self.settings(MEDIA_ROOT=Path(directory)):
            response = self.client.post(self.url, data=data(
                transcript="private spoken words", task_reference="untrusted-other-picture", recording=recording(),
            ))
            self.assertRedirects(response, self.url)
            self.assertEqual(list(Path(directory).iterdir()), [])
        assessment = VoiceBiomarkerAssessment.objects.get()
        self.assertEqual(assessment.created_by, self.doctor)
        self.assertEqual(assessment.patient, self.patient)
        self.assertEqual(assessment.task_reference, COOKIE_JAR_PROMPT_ID)
        self.assertEqual(assessment.measurements["word_count"], 3)
        self.assertNotIn("private spoken", json.dumps(assessment.measurements))
        audit = AuditEvent.objects.get(event_type="voice_biomarkers_created")
        self.assertTrue(audit.metadata["consent_confirmed"])
        self.assertEqual(audit.metadata["picture_prompt_id"], COOKIE_JAR_PROMPT_ID)
        self.assertEqual(audit.object_id, str(assessment.pk))
        self.assertEqual(self.patient.model_runs.count(), 0)
        response = self.client.get(self.url)
        self.assertContains(response, "first saved voice assessment")
        self.assertContains(response, "30.0")
        self.assertContains(response, "What these measurements mean")
        self.assertContains(response, "longest quiet stretch")
        self.assertContains(response, "Picture used for this assessment")
        self.assertNotContains(response, "private spoken words")

    def test_invalid_upload_creates_no_record_or_audit(self):
        self.client.force_login(self.doctor)
        response = self.client.post(self.url, data=data(recording=SimpleUploadedFile("fake.wav", b"bad")))
        self.assertContains(response, "readable, uncompressed PCM")
        self.assertEqual(VoiceBiomarkerAssessment.objects.count(), 0)
        self.assertEqual(AuditEvent.objects.filter(event_type="voice_biomarkers_created").count(), 0)

    def test_older_assessment_keeps_its_original_prompt_reference(self):
        VoiceBiomarkerAssessment.objects.create(
            patient=self.patient, created_by=self.doctor,
            task_reference="earlier-picture-description", language="en",
            measurements={"recording_seconds": 6, "low_energy_fraction": .1,
                          "internal_low_energy_intervals": 1},
        )
        self.client.force_login(self.doctor)
        response = self.client.get(self.url)
        self.assertContains(response, "earlier-picture-description")
        self.assertNotContains(response, "Picture used for this assessment")

    @override_settings(DEBUG=True)
    def test_local_demo_upload_is_labeled_and_needs_no_patient_claims(self):
        self.patient.is_demo = True
        self.patient.save(update_fields=["is_demo"])
        self.client.force_login(self.doctor)
        response = self.client.get(self.url)
        self.assertContains(response, 'name="demo_recording"')
        response = self.client.post(self.url, data={
            "demo_recording": "on", "language": "en", "recording": recording(),
        })
        self.assertRedirects(response, self.url)
        assessment = VoiceBiomarkerAssessment.objects.get()
        self.assertEqual(assessment.task_reference, SYNTHETIC_DEMO_PROMPT_ID)
        self.assertTrue(assessment.measurements["demo_recording"])
        self.assertFalse(assessment.comparison_conditions_confirmed)
        audit = AuditEvent.objects.get(event_type="voice_biomarkers_created")
        self.assertFalse(audit.metadata["consent_confirmed"])
        self.assertIsNone(audit.metadata["picture_prompt_id"])
        response = self.client.get(self.url)
        self.assertContains(response, "Synthetic demo recording")
        self.assertContains(response, "not speech")
        self.assertNotContains(response, "Picture used for this assessment")

    @override_settings(DEBUG=True)
    def test_local_demo_is_unavailable_for_non_demo_patient(self):
        self.client.force_login(self.doctor)
        response = self.client.get(self.url)
        self.assertNotContains(response, 'name="demo_recording"')
        response = self.client.post(self.url, data={
            "demo_recording": "on", "language": "en", "recording": recording(),
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(VoiceBiomarkerAssessment.objects.exists())

    def test_two_uploads_produce_numeric_comparison_and_no_diagnosis(self):
        self.client.force_login(self.doctor)
        for _ in range(2):
            response = self.client.post(self.url, data=data(recording=recording(), comparison_conditions_confirmed=True))
            self.assertEqual(response.status_code, 302)
        response = self.client.get(self.url)
        self.assertContains(response, "changed by +0.0 percentage points")
        self.assertNotContains(response, "cognitive decline")
        self.assertEqual(VoiceBiomarkerAssessment.objects.count(), 2)

    def test_csrf_is_enforced(self):
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.doctor)
        self.assertEqual(client.post(self.url, data=data()).status_code, 403)


class VoiceComparisonTests(SimpleTestCase):
    def item(self, **changes):
        values = dict(task_reference="prompt", language="en", method_version="v1", quality_flags=[],
                      comparison_conditions_confirmed=True,
                      measurements={"low_energy_fraction": .25, "words_per_minute": 100})
        values.update(changes)
        return SimpleNamespace(**values)

    def test_comparison_reports_only_measured_change(self):
        summary = comparison_summary(self.item(measurements={"low_energy_fraction": .31, "words_per_minute": 91}), self.item())
        self.assertIn("+6.0 percentage points", summary[0])
        self.assertIn("100.0 to 91.0", summary[1])

    def test_long_quiet_stretch_is_described_without_diagnosis(self):
        notes = clinician_explanation({"longest_internal_low_energy_seconds": 2.4, "words_per_minute": None}, [])
        self.assertIn("2.4 seconds", notes[0])
        self.assertIn("not a diagnosis", notes[0])
        self.assertIn("does not measure word count", notes[1])

    def test_quality_conditions_and_mismatched_task_suppress_comparison(self):
        for current, previous in [(self.item(quality_flags=["low"]), self.item()),
                                  (self.item(), self.item(quality_flags=["low"])),
                                  (self.item(task_reference="other"), self.item()),
                                  (self.item(language="ne"), self.item()),
                                  (self.item(method_version="v2"), self.item()),
                                  (self.item(comparison_conditions_confirmed=False), self.item())]:
            with self.subTest(current=current):
                self.assertNotIn("changed by", " ".join(comparison_summary(current, previous)))

    def test_synthetic_demo_is_not_compared_with_patient_recordings(self):
        demo = self.item(measurements={"demo_recording": True, "low_energy_fraction": .25})
        self.assertIn("Synthetic demo recording", comparison_summary(demo, self.item())[0])
        self.assertIn("synthetic demo", comparison_summary(self.item(), demo)[0])
