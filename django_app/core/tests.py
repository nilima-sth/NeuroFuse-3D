import datetime
from unittest import skip

from django.contrib.auth import authenticate, get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import PermissionDenied
from django.http import HttpResponse
from django.test import RequestFactory, TestCase
from django.urls import reverse
from django.utils import timezone

from .models import (
    VoiceScreening,
    Appointment,
    CareProfile,
    ChatMessage,
    CognitiveGameResult,
    DoctorVisit,
    CareAlert,
    DoctorProfile,
    HealthNote,
    InferenceJob,
    MemoryTestResult,
    ModelRun,
    MRICase,
    Patient,
    Reminder,
    UserProfile,
    WellnessEntry,
)
from .test_factories import make_doctor


from .views import doctor_required, get_available_doctors_for_slot, is_doctor

User = get_user_model()


class PublicRouteTests(TestCase):
    def test_public_pages_render(self):
        for name in ["home", "login", "signup"]:
            with self.subTest(name=name):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200)

    def test_protected_pages_redirect_to_login(self):
        for name in ["dashboard", "appointments", "wellness", "mri_analysis"]:
            with self.subTest(name=name):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 302)
                self.assertIn(reverse("login"), response.url)

    def test_public_assistant_state_is_limited(self):
        response = self.client.get("/memory-assistant/state/")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_public_assistant_message_does_not_save_private_chat_records(self):
        response = self.client.post(
            "/memory-assistant/message/",
            {"message": "What is Alzheimer"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_public_cannot_create_protected_assistant_data(self):
        response = self.client.post(
            "/memory-assistant/reminders/",
            {
                "reminder_type": "medicine",
                "title": "Morning tablets",
                "reminder_at": "2026-05-02T08:00",
                "notes": "After breakfast",
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(Reminder.objects.count(), 0)

    def test_public_cannot_save_game_result(self):
        response = self.client.post(
            reverse("save_game_result"),
            {
                "game_type": "matching",
                "challenge": "3-pair match",
                "user_response": "3/3 pairs",
                "score": 90,
                "is_successful": "true",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(CognitiveGameResult.objects.count(), 0)


class AuthenticatedWorkspaceTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="caregiver", password="StrongPass123")
        self.client.login(username="caregiver", password="StrongPass123")

    def test_home_redirects_to_dashboard_for_logged_in_user(self):
        response = self.client.get(reverse("home"))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("patient_dashboard"))

    def test_patient_landing_is_explicit_and_uses_patient_navigation(self):
        response = self.client.get(reverse("patient_dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "My dashboard")
        self.assertContains(response, 'class="nf-top-link is-active"')
        self.assertNotContains(response, reverse("patient_list"))

    def test_dashboard_and_private_pages_render(self):
        for name in ["dashboard", "appointments", "wellness"]:
            with self.subTest(name=name):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200)

    def test_dashboard_shows_the_summary_cards(self):
        """Asserts on the panels, not on copy - copy changes with the skin."""
        response = self.client.get(reverse("dashboard"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Latest screening")
        self.assertContains(response, "Next appointments")
        self.assertContains(response, "Latest wellness")
        self.assertContains(response, "Latest game")

    def test_appointment_submission_uses_multistep_booking(self):
        today = timezone.localdate()
        appointment_date = today + datetime.timedelta(days=(7 - today.weekday()) % 7 or 7)
        step_one = self.client.post(
            reverse("appointments"),
            {
                "booking_step": "1",
                "patient_name": "Asha Gurung",
                "email": "asha@example.com",
                "appointment_date": appointment_date.isoformat(),
                "time_window": "morning",
                "notes": "Initial consultation",
            },
        )

        self.assertEqual(step_one.status_code, 200)
        self.assertEqual(Appointment.objects.count(), 0)
        # Step 2 is the clinician chooser: it must offer a real doctor to pick.
        self.assertContains(step_one, 'name="doctor_name"')
        self.assertContains(step_one, 'value="2"')  # booking_step advanced

        step_two = self.client.post(
            reverse("appointments"),
            {
                "booking_step": "2",
                "patient_name": "Asha Gurung",
                "email": "asha@example.com",
                "appointment_date": appointment_date.isoformat(),
                "time_window": "morning",
                "notes": "Initial consultation",
                "doctor_name": "Dr Sharma",
            },
        )

        self.assertEqual(step_two.status_code, 200)
        # Step 3 is the confirmation summary, with the chosen clinician carried through.
        self.assertContains(step_two, "Confirm booking")
        self.assertContains(step_two, "Dr Sharma")

        step_three = self.client.post(
            reverse("appointments"),
            {
                "booking_step": "3",
                "patient_name": "Asha Gurung",
                "email": "asha@example.com",
                "appointment_date": appointment_date.isoformat(),
                "time_window": "morning",
                "notes": "Initial consultation",
                "doctor_name": "Dr Sharma",
            },
        )

        self.assertEqual(step_three.status_code, 302)
        self.assertEqual(Appointment.objects.count(), 1)
        self.assertEqual(Reminder.objects.count(), 1)
        self.assertEqual(Appointment.objects.get().doctor_name, "Dr Sharma")

    def test_wellness_submission_creates_record(self):
        response = self.client.post(
            reverse("wellness"),
            {
                "entry_date": "2026-03-31",
                "mood": "calm",
                "sleep_hours": "7.5",
                "hydration_glasses": 8,
                "walk_minutes": 30,
                "wellness_score": 84,
                "notes": "Steady day",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(WellnessEntry.objects.count(), 1)

    @skip("Retired memory assistant route; removal is covered by AssistantRemovedTests")
    def test_private_assistant_state_bootstraps_welcome_message(self):
        response = self.client.get(reverse("memory_assistant_state"))

        self.assertEqual(response.status_code, 200)
        payload = response.json()["state"]
        self.assertTrue(payload["can_manage_care"])
        self.assertTrue(payload["messages"])
        self.assertEqual(ChatMessage.objects.filter(role=ChatMessage.Role.BOT).count(), 1)

    @skip("Retired memory assistant route; removal is covered by AssistantRemovedTests")
    def test_private_assistant_chat_is_isolated_per_user(self):
        self.client.post(
            reverse("memory_assistant_message"),
            {"message": "set a reminder for April 26 2026 2:14 pm for medicine"},
        )

        other_user = User.objects.create_user(username="second", password="StrongPass123")
        self.client.logout()
        self.client.login(username="second", password="StrongPass123")

        response = self.client.get(reverse("memory_assistant_state"))

        self.assertEqual(response.status_code, 200)
        messages = response.json()["state"]["messages"]
        self.assertEqual(len(messages), 1)
        self.assertIn("memory support companion", messages[0]["message"].lower())

    @skip("Retired memory assistant route; removal is covered by AssistantRemovedTests")
    def test_private_assistant_message_saves_chat_messages(self):
        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "I need a memory test"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(ChatMessage.objects.count(), 2)
        self.assertTrue(response.json()["state"]["can_manage_care"])

    @skip("Retired memory assistant route; reminder form remains tested separately")
    def test_private_assistant_can_create_reminder_from_text(self):
        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "Reminder: medicine; Title: Morning tablets; When: 2026-05-02 08:00; Notes: after breakfast"},
        )

        self.assertEqual(response.status_code, 200)
        reminder = Reminder.objects.get()
        self.assertEqual(reminder.title, "Morning tablets")
        self.assertEqual(reminder.reminder_type, Reminder.ReminderType.MEDICINE)
        self.assertTrue(response.json()["state"]["can_manage_care"])

    @skip("Retired memory assistant route; reminder form remains tested separately")
    def test_private_assistant_can_create_reminder_from_natural_language(self):
        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "set a reminder for April 26 2026 2:14 pm for medicine"},
        )

        self.assertEqual(response.status_code, 200)
        reminder = Reminder.objects.get()
        self.assertEqual(reminder.reminder_type, Reminder.ReminderType.MEDICINE)
        local_reminder = timezone.localtime(reminder.reminder_at)
        self.assertEqual(local_reminder.hour, 14)
        self.assertEqual(local_reminder.minute, 14)

    @skip("Retired memory assistant route; appointment booking remains tested separately")
    def test_private_assistant_can_create_appointment_from_text(self):
        response = self.client.post(
            reverse("memory_assistant_message"),
            {
                "message": (
                    "Appointment: Mina; Email: mina@example.com; Date: 2026-05-09; "
                    "Time: 15:00; Notes: Caregiver attending"
                )
            },
        )

        self.assertEqual(response.status_code, 200)
        appointment = Appointment.objects.get()
        self.assertEqual(appointment.patient_name, "Mina")
        self.assertEqual(Reminder.objects.filter(reminder_type=Reminder.ReminderType.APPOINTMENT).count(), 1)

    @skip("Retired memory assistant route; appointment booking remains tested separately")
    def test_private_assistant_reports_unavailable_appointment_slot(self):
        tomorrow = timezone.localdate() + datetime.timedelta(days=1)
        Appointment.objects.create(
            patient_name="Booked",
            email="booked@example.com",
            appointment_date=tomorrow,
            appointment_time=datetime.time(14, 0),
            time_window="afternoon",
        )

        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "set an appointment for tomorrow 2pm"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(Appointment.objects.count(), 1)
        bot_text = response.json()["state"]["messages"][-1]["message"].lower()
        self.assertIn("sorry", bot_text)
        self.assertIn("not available", bot_text)

    @skip("Retired memory assistant route; appointment booking remains tested separately")
    def test_private_assistant_answers_next_available_appointment(self):
        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "when can i get next appointment"},
        )

        self.assertEqual(response.status_code, 200)
        bot_text = response.json()["state"]["messages"][-1]["message"].lower()
        self.assertIn("next available appointment", bot_text)

    @skip("Retired memory assistant route; doctor directory remains tested separately")
    def test_private_assistant_lists_available_doctors(self):
        profile, _ = CareProfile.objects.get_or_create(user=self.user)
        profile.doctor_name = "Dr Sharma"
        profile.save(update_fields=["doctor_name", "updated_at"])
        response = self.client.post(
            reverse("memory_assistant_message"),
            {"message": "who are the doctors available"},
        )

        self.assertEqual(response.status_code, 200)
        bot_text = response.json()["state"]["messages"][-1]["message"]
        self.assertIn("Dr Sharma", bot_text)

    @skip("Retired memory assistant route; its profile and visit endpoints are unavailable")
    def test_profile_and_doctor_visit_save(self):
        profile_response = self.client.post(
            reverse("memory_assistant_profile_save"),
            {
                "patient_name": "Sita",
                "caregiver_name": "Anita",
                "caregiver_contact": "555-0100",
                "family_contact_name": "Ramesh",
                "family_contact": "555-0200",
                "doctor_name": "Dr Sharma",
                "doctor_contact": "555-0300",
                "next_checkup": "2026-05-06T09:30",
                "doctor_advice": "Daily walk",
                "home_address": "Kathmandu",
                "clinic_address": "Memory Clinic",
                "hospital_address": "City Hospital",
                "alert_threshold": 2,
            },
        )

        self.assertEqual(profile_response.status_code, 200)
        profile = CareProfile.objects.get(user=self.user)
        self.assertEqual(profile.patient_name, "Sita")
        self.assertEqual(profile.alert_threshold, 2)

        visit_response = self.client.post(
            reverse("memory_assistant_doctor_visit_create"),
            {
                "visit_date": "2026-05-01",
                "visited": "on",
                "doctor_name": "Dr Sharma",
                "advice": "Continue exercise",
                "next_checkup": "2026-05-12T11:00",
                "notes": "Review in two weeks",
            },
        )

        self.assertEqual(visit_response.status_code, 200)
        self.assertEqual(DoctorVisit.objects.count(), 1)
        profile.refresh_from_db()
        self.assertEqual(profile.doctor_name, "Dr Sharma")

    @skip("Retired memory assistant route; appointment booking remains tested separately")
    def test_assistant_appointment_endpoint_creates_records(self):
        appointment_date = timezone.localdate() + datetime.timedelta(days=7)
        response = self.client.post(
            reverse("memory_assistant_appointment_create"),
            {
                "patient_name": "Mina",
                "email": "mina@example.com",
                "appointment_date": appointment_date.isoformat(),
                "appointment_time": "15:00",
                "time_window": "afternoon",
                "notes": "Caregiver attending",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(Appointment.objects.count(), 1)
        self.assertEqual(Reminder.objects.filter(reminder_type=Reminder.ReminderType.APPOINTMENT).count(), 1)

    def test_logged_in_user_can_save_game_result(self):
        response = self.client.post(
            reverse("save_game_result"),
            {
                "game_type": "number_sequence",
                "challenge": "4-digit recall",
                "user_response": "2468",
                "score": 100,
                "is_successful": "true",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(CognitiveGameResult.objects.count(), 1)
        result = CognitiveGameResult.objects.get()
        self.assertEqual(result.game_type, CognitiveGameResult.GameType.NUMBER_SEQUENCE)
        self.assertTrue(result.is_successful)


from unittest.mock import patch

class VoiceValidationTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="voice-user", password="StrongPass123")
        self.client.force_login(self.user)

    def test_voice_sample_validation_missing_file(self):
        response = self.client.post(reverse("validate_voice_sample"))
        self.assertEqual(response.status_code, 200)
        self.assertJSONEqual(response.content, {"ok": False, "errors": "Voice sample is required."})

    @patch("ml.voice.pipeline.preprocess_audio")
    @patch("ml.voice.pipeline.extract_audio_feature_values")
    @patch("ml.voice.pipeline._validate_voice_gate")
    def test_voice_sample_validation_success(self, mock_validate, mock_extract, mock_preprocess):
        mock_preprocess.return_value = (16000, None)
        mock_extract.return_value = (None, {"duration_seconds": 30.0})
        
        # Create a dummy voice sample file
        from django.core.files.uploadedfile import SimpleUploadedFile
        dummy_wav = SimpleUploadedFile("voice.wav", b"fake audio bytes", content_type="audio/wav")
        
        response = self.client.post(
            reverse("validate_voice_sample"),
            {
                "voice_sample": dummy_wav,
                "age": "65",
                "gender": "1",
                "mmse": "25",
            }
        )
        self.assertEqual(response.status_code, 200)
        self.assertJSONEqual(response.content, {"ok": True})
        
        # Verify mock calls
        mock_preprocess.assert_called_once()
        mock_extract.assert_called_once()
        mock_validate.assert_called_once()

    @patch("ml.voice.pipeline.preprocess_audio")
    @patch("ml.voice.pipeline.extract_audio_feature_values")
    @patch("ml.voice.pipeline._validate_voice_gate")
    def test_voice_sample_validation_failure(self, mock_validate, mock_extract, mock_preprocess):
        mock_preprocess.return_value = (16000, None)
        mock_extract.return_value = (None, {"duration_seconds": 15.0})
        
        # Raise error in gate validation
        mock_validate.side_effect = ValueError("Voice screening quality gate failed: Recording is too short (15.0s). Minimum required is 29s.")
        
        # Create a dummy voice sample file
        from django.core.files.uploadedfile import SimpleUploadedFile
        dummy_wav = SimpleUploadedFile("voice.wav", b"fake audio bytes", content_type="audio/wav")
        
        response = self.client.post(
            reverse("validate_voice_sample"),
            {
                "voice_sample": dummy_wav,
                "age": "65",
                "gender": "1",
                "mmse": "25",
            }
        )
        self.assertEqual(response.status_code, 200)
        self.assertJSONEqual(
            response.content,
            {"ok": False, "errors": "Recording is too short (15.0s). Minimum required is 29s."}
        )


class XGBoostScreeningTests(TestCase):
    def setUp(self):
        self.user = make_doctor("caregiver@example.com", password="StrongPass123")
        self.client.login(username="caregiver@example.com", password="StrongPass123")

    @patch("core.diagnostics.predict_lifestyle")
    def _legacy_screening_with_skipped_voice(self, mock_predict_lifestyle):
        mock_predict_lifestyle.return_value = {
            "label": "Alzheimer's Unlikely",
            "prediction": 0,
            "probability": 15.0,
            "submitted_features": {},
            "model_source": "test_model.pkl",
            "model_strategy": "test_strategy",
        }
        
        payload = {
            "age": 68,
            "gender": "1",
            "mmse": 28.0,
            "functional_assessment": 8.0,
            "adl": 9.0,
            "memory_complaints": "0",
            "behavioral_problems": "0",
        }
        
        response = self.client.post(reverse("xgboost_screening"), payload)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Lifestyle screening completed (Voice skipped)")
        self.assertEqual(response.context["lifestyle_result"]["label"], "Alzheimer's Unlikely")
        mock_predict_lifestyle.assert_called_once()

    @patch("core.diagnostics.predict_lifestyle")
    @patch("core.views.predict_voice")
    def _legacy_screening_with_voice_provided(self, mock_predict_voice, mock_predict_lifestyle):
        mock_predict_lifestyle.return_value = {
            "label": "Alzheimer's Unlikely",
            "prediction": 0,
            "probability": 15.0,
            "submitted_features": {},
            "model_source": "test_model.pkl",
            "model_strategy": "test_strategy",
        }
        mock_predict_voice.return_value = {
            "label": "Alzheimer's Unlikely",
            "prediction": 0,
            "probability": 20.0,
            "diagnostics": {
                "sample_rate": 16000,
                "duration_seconds": 30.0,
                "voiced_seconds": 20.0,
                "pause_seconds": 10.0,
            },
            "transcript": "Test recording transcript words words words words words words words words words words words words words words words words words words words words",
        }
        
        from django.core.files.uploadedfile import SimpleUploadedFile
        dummy_wav = SimpleUploadedFile("voice.wav", b"fake audio bytes", content_type="audio/wav")
        
        payload = {
            "age": 68,
            "gender": "1",
            "mmse": 28.0,
            "functional_assessment": 8.0,
            "adl": 9.0,
            "memory_complaints": "0",
            "behavioral_problems": "0",
            "voice_sample": dummy_wav,
            "transcript": "Test recording transcript words words words words words words words words words words words words words words words words words words words words",
        }
        
        response = self.client.post(reverse("xgboost_screening"), payload)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Lifestyle and combined screening completed.")
        self.assertContains(response, "Voice screening completed.")
        self.assertEqual(response.context["lifestyle_result"]["label"], "Alzheimer's Unlikely")
        self.assertEqual(response.context["voice_result"]["label"], "Alzheimer's Unlikely")
        mock_predict_lifestyle.assert_called_once()
        mock_predict_voice.assert_called_once()

    def test_screening_missing_required_fields(self):
        # mmse and adl are required, but omitted here
        payload = {
            "age": 68,
            "gender": "1",
            "functional_assessment": 8.0,
            "memory_complaints": "0",
            "behavioral_problems": "0",
        }
        response = self.client.post(reverse("xgboost_screening"), payload)
        self.assertEqual(response.status_code, 200)
        # Form should be invalid and show error list
        self.assertContains(response, "Please fix these fields before running screening")

    def _legacy_predict_lifestyle_real_logic(self):
        from core.diagnostics import predict_lifestyle
        
        low_risk_payload = {
            "age": 65,
            "gender": 1,
            "ethnicity": 0,
            "education_level": 2,
            "height_cm": 170.0,
            "weight_kg": 70.0,
            "calculated_bmi": 24.22,
            "smoking": 0,
            "alcohol_consumption": 0.0,
            "physical_activity": 8.0,
            "diet_quality": 8.0,
            "sleep_quality": 8.0,
            "family_history_alzheimers": 0,
            "cardiovascular_disease": 0,
            "diabetes": 0,
            "depression": 0,
            "head_injury": 0,
            "hypertension": 0,
            "systolic_bp": 120,
            "diastolic_bp": 80,
            "cholesterol_total": 180.0,
            "cholesterol_ldl": 100.0,
            "cholesterol_hdl": 50.0,
            "cholesterol_triglycerides": 150.0,
            "mmse": 29.0,
            "functional_assessment": 9.0,
            "memory_complaints": 0,
            "behavioral_problems": 0,
            "adl": 9.0,
            "confusion": 0,
            "disorientation": 0,
            "personality_changes": 0,
            "difficulty_completing_tasks": 0,
            "forgetfulness": 0,
        }
        
        high_risk_payload = {
            "age": 85,
            "gender": 0,
            "ethnicity": 0,
            "education_level": 0,
            "height_cm": 160.0,
            "weight_kg": 50.0,
            "calculated_bmi": 19.53,
            "smoking": 1,
            "alcohol_consumption": 15.0,
            "physical_activity": 1.0,
            "diet_quality": 2.0,
            "sleep_quality": 4.0,
            "family_history_alzheimers": 1,
            "cardiovascular_disease": 1,
            "diabetes": 1,
            "depression": 1,
            "head_injury": 1,
            "hypertension": 1,
            "systolic_bp": 160,
            "diastolic_bp": 100,
            "cholesterol_total": 280.0,
            "cholesterol_ldl": 180.0,
            "cholesterol_hdl": 30.0,
            "cholesterol_triglycerides": 250.0,
            "mmse": 12.0,
            "functional_assessment": 2.0,
            "memory_complaints": 1,
            "behavioral_problems": 1,
            "adl": 2.0,
            "confusion": 1,
            "disorientation": 1,
            "personality_changes": 1,
            "difficulty_completing_tasks": 1,
            "forgetfulness": 1,
        }
        
        result_low = predict_lifestyle(low_risk_payload)
        result_high = predict_lifestyle(high_risk_payload)
        
        self.assertNotAlmostEqual(result_low["probability"], 60.134053, places=3)
        self.assertNotAlmostEqual(result_high["probability"], 60.134053, places=3)
        self.assertGreater(result_high["probability"], result_low["probability"])


class MRIPredictionIntegrationTests(TestCase):
    """MRI uploads enqueue durable work without running the model in-process."""

    def setUp(self):
        self.user = User.objects.create_user(username="caregiver", password="StrongPass123")
        self.user.profile.role = UserProfile.Role.DOCTOR
        self.user.profile.approved = True
        self.user.profile.save(update_fields=["role", "approved"])
        self.patient = Patient.objects.create(doctor=self.user, full_name="Synthetic MRI patient")
        self.client.login(username="caregiver", password="StrongPass123")

    @staticmethod
    def _synthetic_nii_file():
        import io
        import nibabel as nib
        import numpy as np
        from django.core.files.uploadedfile import SimpleUploadedFile

        volume = nib.Nifti1Image(np.zeros((10, 10, 10), dtype=np.float32), affine=np.eye(4))
        buffer = io.BytesIO()
        file_holder = nib.FileHolder(fileobj=buffer)
        volume.file_map["image"] = file_holder
        volume.to_file_map()
        buffer.seek(0)
        return SimpleUploadedFile("scan.nii", buffer.read(), content_type="application/octet-stream")

    def test_mri_analysis_upload_creates_durable_job(self):
        response = self.client.post(
            reverse("mri_analysis"),
            {
                "patient": self.patient.pk,
                "scan_reference": "TEST-MRI-001",
                "scan_date": "2026-03-30",
                "scan_file": self._synthetic_nii_file(),
                "findings_summary": "Test upload.",
            },
        )

        self.assertEqual(response.status_code, 302)
        case = MRICase.objects.get(scan_reference="TEST-MRI-001")
        self.assertEqual(case.status, MRICase.Status.PROCESSING)
        self.assertRedirects(response, reverse("mri_case_detail", args=[case.pk]))
        self.assertEqual(case.inference_job.status, InferenceJob.Status.QUEUED)
        self.assertEqual(case.inference_job.attempts, 0)

    def test_mri_upload_does_not_start_an_in_process_thread(self):
        with patch("threading.Thread") as mock_thread:
            self.client.post(
                reverse("mri_analysis"),
                {
                    "patient": self.patient.pk,
                    "scan_reference": "TEST-MRI-002",
                    "scan_date": "2026-03-30",
                    "scan_file": self._synthetic_nii_file(),
                },
            )

        mock_thread.assert_not_called()
        self.assertTrue(InferenceJob.objects.filter(mri_case__scan_reference="TEST-MRI-002").exists())

    def test_mri_analysis_rejects_non_nii_upload(self):
        from django.core.files.uploadedfile import SimpleUploadedFile

        response = self.client.post(
            reverse("mri_analysis"),
            {
                "patient": self.patient.pk,
                "scan_reference": "TEST-MRI-003",
                "scan_date": "2026-03-30",
                "scan_file": SimpleUploadedFile("scan.jpg", b"not-a-scan", content_type="image/jpeg"),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(MRICase.objects.filter(scan_reference="TEST-MRI-003").exists())


class MRICaseDataIsolationTests(TestCase):
    def setUp(self):
        self.user_a = User.objects.create_user(username="user_a", password="StrongPass123")
        self.user_b = User.objects.create_user(username="user_b", password="StrongPass123")
        for user in (self.user_a, self.user_b):
            user.profile.role = UserProfile.Role.DOCTOR
            user.profile.approved = True
            user.profile.save(update_fields=["role", "approved"])
        
        # Create an MRI case associated with user_a
        self.case_a = MRICase.objects.create(
            user=self.user_a,
            scan_reference="USER-A-SCAN",
            scan_date="2026-06-12",
            assessment_level=MRICase.AssessmentLevel.NON_DEMENTED,
            status=MRICase.Status.COMPLETE
        )
        
        # Create an MRI case associated with user_b
        self.case_b = MRICase.objects.create(
            user=self.user_b,
            scan_reference="USER-B-SCAN",
            scan_date="2026-06-12",
            assessment_level=MRICase.AssessmentLevel.NON_DEMENTED,
            status=MRICase.Status.COMPLETE
        )

    def test_dashboard_filters_by_user(self):
        # Log in as user_a
        self.client.login(username="user_a", password="StrongPass123")
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        recent_cases = response.context["recent_cases"]
        self.assertEqual(len(recent_cases), 1)
        self.assertEqual(recent_cases[0].scan_reference, "USER-A-SCAN")
        self.assertEqual(response.context["stats"]["mri_cases"], 1)

        # Log in as user_b
        self.client.login(username="user_b", password="StrongPass123")
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        recent_cases = response.context["recent_cases"]
        self.assertEqual(len(recent_cases), 1)
        self.assertEqual(recent_cases[0].scan_reference, "USER-B-SCAN")
        self.assertEqual(response.context["stats"]["mri_cases"], 1)

    def test_mri_analysis_filters_by_user(self):
        # Log in as user_a
        self.client.login(username="user_a", password="StrongPass123")
        response = self.client.get(reverse("mri_analysis"))
        self.assertEqual(response.status_code, 200)
        cases = response.context["cases"]
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].scan_reference, "USER-A-SCAN")

        # Trying to access user_b's case detail should return 404
        response = self.client.get(reverse("mri_case_detail", kwargs={"case_id": self.case_b.pk}))
        self.assertEqual(response.status_code, 404)

        # Accessing own case detail should succeed
        response = self.client.get(reverse("mri_case_detail", kwargs={"case_id": self.case_a.pk}))
        self.assertEqual(response.status_code, 200)




# ---------------------------------------------------------------------------
# Authentication, roles, and access control
# ---------------------------------------------------------------------------


class PatientSignupTests(TestCase):
    """Public registration. Must only ever produce patient accounts."""

    VALID = {
        "full_name": "Ada Lovelace",
        "email": "ada@example.com",
        "password1": "NeuroPass!2026x",
        "password2": "NeuroPass!2026x",
    }

    def test_signup_creates_patient_profile(self):
        response = self.client.post(reverse("signup"), self.VALID)

        self.assertEqual(response.status_code, 302)
        user = User.objects.get(email="ada@example.com")
        self.assertEqual(user.profile.role, UserProfile.Role.PATIENT)
        self.assertEqual(user.profile.full_name, "Ada Lovelace")

    def test_username_is_set_to_email(self):
        self.client.post(reverse("signup"), self.VALID)
        self.assertEqual(User.objects.get(email="ada@example.com").username, "ada@example.com")

    def test_full_name_is_split_into_first_and_last(self):
        self.client.post(reverse("signup"), self.VALID)
        user = User.objects.get(email="ada@example.com")
        self.assertEqual(user.first_name, "Ada")
        self.assertEqual(user.last_name, "Lovelace")

    def test_password_is_hashed_not_stored_raw(self):
        self.client.post(reverse("signup"), self.VALID)
        user = User.objects.get(email="ada@example.com")
        self.assertNotIn(self.VALID["password1"], user.password)
        self.assertTrue(user.check_password(self.VALID["password1"]))

    def test_user_is_logged_in_after_signup(self):
        response = self.client.post(reverse("signup"), self.VALID, follow=True)
        self.assertTrue(response.context["user"].is_authenticated)

    def test_duplicate_email_is_rejected_case_insensitively(self):
        self.client.post(reverse("signup"), self.VALID)
        # Signup logs the user in, and an authenticated visitor is redirected
        # away from /signup/ - so the duplicate must come from a fresh session.
        self.client.logout()

        dupe = {**self.VALID, "email": "ADA@example.com"}
        response = self.client.post(reverse("signup"), dupe)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(User.objects.filter(email__iexact="ada@example.com").count(), 1)
        self.assertContains(response, "already exists")

    def test_mismatched_passwords_are_rejected(self):
        payload = {**self.VALID, "password2": "SomethingElse!99"}
        response = self.client.post(reverse("signup"), payload)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(email="ada@example.com").exists())

    def test_weak_password_is_rejected(self):
        payload = {**self.VALID, "password1": "abc", "password2": "abc"}
        response = self.client.post(reverse("signup"), payload)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(email="ada@example.com").exists())

    def test_posted_role_field_cannot_create_a_doctor(self):
        """A client-supplied role must be ignored - this is the escalation case."""
        response = self.client.post(reverse("signup"), {**self.VALID, "role": "doctor"})

        self.assertEqual(response.status_code, 302)
        user = User.objects.get(email="ada@example.com")
        self.assertEqual(user.profile.role, UserProfile.Role.PATIENT)


class EmailLoginTests(TestCase):
    def setUp(self):
        self.password = "NeuroPass!2026x"
        self.user = User.objects.create_user(
            username="grace@example.com", email="grace@example.com", password=self.password,
        )

    def test_login_with_email_succeeds(self):
        response = self.client.post(
            reverse("login"), {"username": "grace@example.com", "password": self.password}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("patient_dashboard"))

    def test_email_match_is_case_insensitive(self):
        response = self.client.post(
            reverse("login"), {"username": "GRACE@EXAMPLE.COM", "password": self.password}
        )
        self.assertEqual(response.status_code, 302)

    def test_wrong_password_is_rejected(self):
        response = self.client.post(
            reverse("login"), {"username": "grace@example.com", "password": "wrong"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["user"].is_authenticated)

    def test_unknown_email_is_rejected(self):
        response = self.client.post(
            reverse("login"), {"username": "nobody@example.com", "password": self.password}
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["user"].is_authenticated)

    def test_inactive_user_cannot_log_in(self):
        self.user.is_active = False
        self.user.save()

        response = self.client.post(
            reverse("login"), {"username": "grace@example.com", "password": self.password}
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["user"].is_authenticated)

    def test_next_url_is_honoured(self):
        response = self.client.post(
            reverse("login"),
            {"username": "grace@example.com", "password": self.password, "next": reverse("wellness")},
        )
        self.assertEqual(response.url, reverse("wellness"))

    def test_superuser_can_still_log_in_with_username(self):
        """ModelBackend must stay active so /admin/ access is not lost."""
        User.objects.create_superuser("root", "root@example.com", self.password)

        response = self.client.post(
            reverse("login"), {"username": "root", "password": self.password}
        )
        # The form's EmailField rejects a bare username, but the backend itself
        # must still authenticate it - that is what /admin/ relies on.
        self.assertIsNotNone(authenticate(username="root", password=self.password))

    def test_authenticated_user_is_redirected_away_from_login(self):
        self.client.login(username="grace@example.com", password=self.password)
        response = self.client.get(reverse("login"))
        self.assertEqual(response.status_code, 302)


class RoleAccessTests(TestCase):
    def setUp(self):
        self.password = "NeuroPass!2026x"
        self.patient = User.objects.create_user(
            username="pat@example.com", email="pat@example.com", password=self.password,
        )
        self.doctor = User.objects.create_user(
            username="doc@example.com", email="doc@example.com", password=self.password,
        )
        self.doctor.profile.role = UserProfile.Role.DOCTOR
        self.doctor.profile.save()

    def test_profile_is_created_automatically(self):
        self.assertTrue(hasattr(self.patient, "profile"))
        self.assertEqual(self.patient.profile.role, UserProfile.Role.PATIENT)

    def test_superuser_gets_doctor_role(self):
        root = User.objects.create_superuser("root", "root@example.com", self.password)
        self.assertEqual(root.profile.role, UserProfile.Role.DOCTOR)

    def test_is_doctor_helper(self):
        self.assertFalse(is_doctor(self.patient))
        self.assertTrue(is_doctor(self.doctor))

    def test_posted_role_at_login_does_not_grant_doctor_access(self):
        """The sign-in page's role tiles are cosmetic and must grant nothing."""
        self.client.post(
            reverse("login"),
            {"username": "pat@example.com", "password": self.password, "role": "doctor"},
        )
        self.patient.refresh_from_db()
        self.assertEqual(self.patient.profile.role, UserProfile.Role.PATIENT)
        self.assertFalse(is_doctor(self.patient))

    def _clinical_view(self):
        @doctor_required
        def view(request):
            return HttpResponse("clinical")
        return view

    def test_doctor_required_blocks_patients(self):
        request = RequestFactory().get("/clinical/")
        request.user = self.patient
        with self.assertRaises(PermissionDenied):
            self._clinical_view()(request)

    def test_doctor_required_allows_doctors(self):
        request = RequestFactory().get("/clinical/")
        request.user = self.doctor
        self.assertEqual(self._clinical_view()(request).status_code, 200)

    def test_doctor_required_redirects_anonymous_to_login(self):
        request = RequestFactory().get("/clinical/")
        request.user = AnonymousUser()
        response = self._clinical_view()(request)
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)


class AuthPageRenderTests(TestCase):
    """The sign-in page is a port of a design that used {{ }} bindings of its
    own; these guard against porting regressions."""

    def test_login_and_signup_share_one_template(self):
        for name in ("login", "signup"):
            with self.subTest(page=name):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200)
                self.assertTemplateUsed(response, "pages/login.html")

    def test_active_tab_differs_per_url(self):
        self.assertEqual(self.client.get(reverse("login")).context["active_tab"], "signin")
        self.assertEqual(self.client.get(reverse("signup")).context["active_tab"], "create")

    def test_both_forms_are_present_with_csrf(self):
        html = self.client.get(reverse("login")).content.decode()
        for field in ('name="username"', 'name="full_name"', 'name="password1"',
                      'name="csrfmiddlewaretoken"'):
            with self.subTest(field=field):
                self.assertIn(field, html)

    def test_no_unresolved_template_bindings_leak(self):
        html = self.client.get(reverse("login")).content.decode()
        self.assertNotIn("{{", html)
        self.assertNotIn("{%", html)


class PatientRecordTests(TestCase):
    """Clinician-managed patient records.

    The property that matters is per-doctor scoping: a doctor must not be able
    to reach another doctor's patient by guessing the id.
    """

    def setUp(self):
        self.password = "NeuroPass!2026x"
        self.doctor = self._make_doctor("doc@example.com")
        self.other_doctor = self._make_doctor("other@example.com")
        self.patient_user = User.objects.create_user(
            username="pat@example.com", email="pat@example.com", password=self.password,
        )
        self.record = Patient.objects.create(doctor=self.doctor, full_name="Anita Sharma")
        self.other_record = Patient.objects.create(
            doctor=self.other_doctor, full_name="Bikash Rai",
        )

    def _make_doctor(self, email):
        user = User.objects.create_user(
            username=email, email=email, password=self.password,
        )
        user.profile.role = UserProfile.Role.DOCTOR
        user.profile.save()
        return user

    def _login(self, user):
        self.assertTrue(self.client.login(username=user.email, password=self.password))

    # --- access control ---------------------------------------------------

    def test_patient_user_is_refused(self):
        self._login(self.patient_user)
        for name, args in [
            ("patient_list", []),
            ("patient_create", []),
            ("patient_detail", [self.record.pk]),
            ("patient_edit", [self.record.pk]),
        ]:
            with self.subTest(view=name):
                response = self.client.get(reverse(name, args=args))
                self.assertEqual(response.status_code, 403)

    def test_anonymous_is_redirected_to_login(self):
        response = self.client.get(reverse("patient_list"))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response["Location"])

    def test_doctor_cannot_open_another_doctors_patient(self):
        self._login(self.doctor)
        response = self.client.get(reverse("patient_detail", args=[self.other_record.pk]))
        self.assertEqual(response.status_code, 404)

    def test_doctor_cannot_edit_another_doctors_patient(self):
        self._login(self.doctor)
        response = self.client.post(
            reverse("patient_edit", args=[self.other_record.pk]),
            {"full_name": "Hijacked", "stage": Patient.Stage.MODERATE_SEVERE},
        )
        self.assertEqual(response.status_code, 404)
        self.other_record.refresh_from_db()
        self.assertEqual(self.other_record.full_name, "Bikash Rai")

    def test_list_shows_only_own_patients(self):
        self._login(self.doctor)
        response = self.client.get(reverse("patient_list"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Anita Sharma")
        self.assertNotContains(response, "Bikash Rai")

    # --- behaviour --------------------------------------------------------

    def test_create_assigns_the_signed_in_doctor(self):
        self._login(self.doctor)
        response = self.client.post(
            reverse("patient_create"),
            {
                "full_name": "Kabita Thapa",
                "email": "kabita@example.com",
                "phone": "",
                "date_of_birth": "1950-04-02",
                "stage": Patient.Stage.EARLY_IMPAIRMENT,
                "last_visit": "",
                "notes": "",
            },
        )
        created = Patient.objects.get(full_name="Kabita Thapa")
        self.assertRedirects(response, reverse("patient_detail", args=[created.pk]))
        self.assertEqual(created.doctor, self.doctor)

    def test_posted_doctor_field_is_ignored(self):
        """Assignment comes from the session, never from posted data."""
        self._login(self.doctor)
        self.client.post(
            reverse("patient_create"),
            {
                "full_name": "Ram Gurung",
                "stage": Patient.Stage.NON_DEMENTED,
                "doctor": self.other_doctor.pk,
            },
        )
        self.assertEqual(Patient.objects.get(full_name="Ram Gurung").doctor, self.doctor)

    def test_record_can_be_linked_to_an_account(self):
        self.record.user = self.patient_user
        self.record.save()
        self.assertTrue(self.record.has_account)
        self.assertEqual(self.patient_user.patient_record, self.record)

    def test_record_without_account_is_valid(self):
        self.assertIsNone(self.record.user)
        self.assertFalse(self.record.has_account)

    def test_age_is_derived_from_date_of_birth(self):
        self.assertIsNone(self.record.age)
        today = timezone.localdate()
        self.record.date_of_birth = today.replace(year=today.year - 70)
        self.assertEqual(self.record.age, 70)

    def test_search_and_stage_filters(self):
        Patient.objects.create(
            doctor=self.doctor, full_name="Anita Koirala", stage=Patient.Stage.MODERATE_SEVERE,
        )
        self._login(self.doctor)

        response = self.client.get(reverse("patient_list"), {"q": "Koirala"})
        self.assertContains(response, "Anita Koirala")
        self.assertNotContains(response, "Anita Sharma")

        response = self.client.get(reverse("patient_list"), {"stage": Patient.Stage.MODERATE_SEVERE})
        self.assertContains(response, "Anita Koirala")
        self.assertNotContains(response, "Anita Sharma")

    def test_sidebar_shows_patients_link_only_to_doctors(self):
        self._login(self.doctor)
        self.assertContains(self.client.get(reverse("dashboard")), reverse("patient_list"))

        self.client.logout()
        self._login(self.patient_user)
        self.assertNotContains(self.client.get(reverse("dashboard")), reverse("patient_list"))


class PerUserIsolationTests(TestCase):
    """Care data must not leak between accounts.

    These models were global until the ownership FKs landed - every user saw
    every other user's wellness logs, game scores, alerts, and care profile.
    One test per model, each asserting the *negative*: user B cannot see user
    A's row.
    """

    def setUp(self):
        self.password = "NeuroPass!2026x"
        self.alice = User.objects.create_user(
            username="alice@example.com", email="alice@example.com", password=self.password,
        )
        self.bob = User.objects.create_user(
            username="bob@example.com", email="bob@example.com", password=self.password,
        )

    def _login(self, user):
        self.assertTrue(self.client.login(username=user.email, password=self.password))

    def test_wellness_history_is_per_user(self):
        WellnessEntry.objects.create(
            user=self.alice, entry_date=datetime.date(2026, 5, 1),
            mood=WellnessEntry.Mood.CALM, sleep_hours=8, hydration_glasses=6,
            walk_minutes=30, wellness_score=90, notes="alice-only-note",
        )
        self._login(self.bob)
        response = self.client.get(reverse("wellness"))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "alice-only-note")

        self._login(self.alice)
        self.assertContains(self.client.get(reverse("wellness")), "alice-only-note")

    def test_wellness_entry_is_saved_against_the_author(self):
        self._login(self.bob)
        self.client.post(reverse("wellness"), {
            "entry_date": "2026-05-02", "mood": WellnessEntry.Mood.CALM,
            "sleep_hours": "7.5", "hydration_glasses": "5",
            "walk_minutes": "20", "wellness_score": "80", "notes": "bobs entry",
        })
        entry = WellnessEntry.objects.get(notes="bobs entry")
        self.assertEqual(entry.user, self.bob)

    def test_game_result_is_saved_against_the_author(self):
        self._login(self.bob)
        response = self.client.post(reverse("save_game_result"), {
            "game_type": CognitiveGameResult.GameType.MATCHING,
            "challenge": "pairs", "user_response": "ok",
            "is_successful": "true", "score": "80",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(CognitiveGameResult.objects.get().user, self.bob)

    def test_dashboard_counts_are_per_user(self):
        for _ in range(3):
            CognitiveGameResult.objects.create(
                user=self.alice, game_type=CognitiveGameResult.GameType.MATCHING,
                challenge="c", user_response="r", is_successful=True, score=50,
            )
        self._login(self.bob)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.context["game_sessions_count"], 0)

        self._login(self.alice)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.context["game_sessions_count"], 3)

    @skip("Retired memory assistant profile endpoint; protected data routes are tested separately")
    def test_care_profile_is_not_shared(self):
        """Previously a single row (pk=1) served every account."""
        self._login(self.alice)
        self.client.post(reverse("memory_assistant_profile_save"), {
            "patient_name": "Alice Patient", "caregiver_name": "", "caregiver_contact": "",
            "family_contact_name": "", "family_contact": "", "doctor_name": "",
            "doctor_contact": "", "doctor_advice": "", "home_address": "",
            "clinic_address": "", "hospital_address": "", "alert_threshold": 3,
        })
        self._login(self.bob)
        state = self.client.get(reverse("memory_assistant_state")).json()["state"]
        self.assertNotEqual(state["profile"]["patient_name"], "Alice Patient")
        self.assertEqual(CareProfile.objects.count(), 2)

    @skip("Retired memory assistant state endpoint; protected data routes are tested separately")
    def test_assistant_state_hides_other_users_care_data(self):
        CareAlert.objects.create(
            user=self.alice, alert_type=CareAlert.AlertType.MEMORY, message="alice alert",
        )
        HealthNote.objects.create(
            user=self.alice, note_type=HealthNote.NoteType.DAILY,
            title="alice note", details="private",
        )
        MemoryTestResult.objects.create(
            user=self.alice, test_type=MemoryTestResult.TestType.ORIENTATION,
            prompt="p", expected_answer="a", user_answer="a", is_correct=True, score=1,
        )
        self._login(self.bob)
        state = self.client.get(reverse("memory_assistant_state")).json()["state"]
        self.assertEqual(state["alerts"], [])
        self.assertEqual(state["health_notes"], [])
        self.assertEqual(state["memory_results"], [])

    def test_cannot_resolve_another_users_alert(self):
        alert = CareAlert.objects.create(
            user=self.alice, alert_type=CareAlert.AlertType.MEMORY, message="alice alert",
        )
        self._login(self.bob)
        response = self.client.post(
            f"/memory-assistant/alerts/{alert.pk}/resolve/"
        )
        self.assertEqual(response.status_code, 404)
        alert.refresh_from_db()
        self.assertTrue(alert.is_active)


class DoctorDirectoryTests(TestCase):
    """Appointments must be reachable from the clinician's account.

    Before the directory became rows, `Appointment.doctor_name` held free text
    copied from a hardcoded Python list, so a clinician who signed in had no way
    to query their own schedule.
    """

    def setUp(self):
        self.password = "NeuroPass!2026x"
        self.patient = User.objects.create_user(
            username="pat@example.com", email="pat@example.com", password=self.password,
        )

    def test_seed_migration_created_the_directory(self):
        self.assertEqual(DoctorProfile.objects.count(), 4)
        self.assertEqual(
            sorted(DoctorProfile.objects.values_list("display_name", flat=True)),
            ["Dr Chen", "Dr Lopez", "Dr Patel", "Dr Sharma"],
        )

    def test_seeded_doctors_have_the_doctor_role(self):
        for profile in DoctorProfile.objects.select_related("user"):
            with self.subTest(doctor=profile.display_name):
                self.assertEqual(profile.user.profile.role, UserProfile.Role.DOCTOR)
                self.assertTrue(is_doctor(profile.user))

    def test_seeded_doctors_cannot_be_signed_into(self):
        """Seeded accounts get an unusable password - no back door."""
        for profile in DoctorProfile.objects.select_related("user"):
            with self.subTest(doctor=profile.display_name):
                self.assertFalse(profile.user.has_usable_password())
                self.assertIsNone(
                    authenticate(username=profile.user.email, password=self.password)
                )

    def test_availability_comes_from_the_database(self):
        monday = datetime.date(2026, 8, 17)   # a Monday -> weekday 0
        names = {d["name"] for d in get_available_doctors_for_slot(monday, "morning")}
        self.assertEqual(names, {"Dr Sharma", "Dr Lopez"})

        names = {d["name"] for d in get_available_doctors_for_slot(monday, "evening")}
        self.assertEqual(names, {"Dr Lopez"})

    def test_marking_a_doctor_unavailable_removes_them_from_booking(self):
        monday = datetime.date(2026, 8, 17)
        profile = DoctorProfile.objects.get(display_name="Dr Sharma")
        profile.accepting_patients = False
        profile.save(update_fields=["accepting_patients"])
        names = {d["name"] for d in get_available_doctors_for_slot(monday, "morning")}
        self.assertNotIn("Dr Sharma", names)

    def test_booking_links_the_appointment_to_the_clinician(self):
        sharma = DoctorProfile.objects.get(display_name="Dr Sharma").user
        self.client.login(username=self.patient.email, password=self.password)
        today = timezone.localdate()
        days_until_monday = (7 - today.weekday()) % 7 or 7
        appointment_date = today + datetime.timedelta(days=days_until_monday)

        payload = {
            "patient_name": "Sita", "email": "sita@example.com",
            "appointment_date": appointment_date.isoformat(), "time_window": "morning",
            "notes": "bring MRI report",
        }
        self.client.post(reverse("appointments"), {**payload, "booking_step": "1"})
        self.client.post(reverse("appointments"), {
            **payload, "booking_step": "3", "doctor_name": "Dr Sharma",
        })

        appointment = Appointment.objects.get()
        self.assertEqual(appointment.doctor, sharma)
        self.assertEqual(appointment.user, self.patient)
        self.assertEqual(appointment.doctor_name, "Dr Sharma")

    def test_clinician_can_query_their_own_schedule(self):
        sharma = DoctorProfile.objects.get(display_name="Dr Sharma").user
        patel = DoctorProfile.objects.get(display_name="Dr Patel").user
        Appointment.objects.create(
            doctor=sharma, patient_name="Sita", email="s@example.com",
            appointment_date=datetime.date(2026, 8, 17), time_window="morning",
        )
        Appointment.objects.create(
            doctor=patel, patient_name="Ram", email="r@example.com",
            appointment_date=datetime.date(2026, 8, 18), time_window="afternoon",
        )

        self.assertEqual(
            list(sharma.doctor_appointments.values_list("patient_name", flat=True)),
            ["Sita"],
        )
        self.assertEqual(
            list(patel.doctor_appointments.values_list("patient_name", flat=True)),
            ["Ram"],
        )

    def test_appointment_links_to_a_patient_record(self):
        doctor = User.objects.create_user(
            username="doc@example.com", email="doc@example.com", password=self.password,
        )
        doctor.profile.role = UserProfile.Role.DOCTOR
        doctor.profile.save()
        record = Patient.objects.create(doctor=doctor, full_name="Sita Rai")
        Appointment.objects.create(
            patient=record, doctor=doctor, patient_name="Sita Rai",
            email="s@example.com", appointment_date=datetime.date(2026, 8, 17),
            time_window="morning",
        )
        self.assertEqual(record.appointments.count(), 1)


class VoiceScreeningRecordTests(TestCase):
    """Persistence of predict_voice output via VoiceScreening.record()."""

    def setUp(self):
        self.user = User.objects.create_user(
            username="screened@example.com", email="screened@example.com", password="pw-12345"
        )
        self.other = User.objects.create_user(
            username="other@example.com", email="other@example.com", password="pw-12345"
        )
        self.result = {
            "label": "Alzheimer's Likely",
            "probability": 78.4,
            "decision_threshold": 55.0,
            "feature_coverage": 91.2,
            "reliability": {"score": 0.83, "outlier_rate": 0.07},
            "transcript_source": "iflytek",
            "transcript_word_count": 62,
            "transcript_confidence": 88.0,
            "model_source": "voice_xgb_ensemble.pkl",
            "warnings": ["Try a longer recording."],
            "provider_scores": {"xgb": 0.78},
            "diagnostics": {"duration_seconds": 31.5},
        }
        self.metadata = {"age": 74, "sex": "F", "mmse": 22.0}

    def test_record_persists_every_field(self):
        row = VoiceScreening.record(
            self.result, user=self.user, metadata=self.metadata,
            source=VoiceScreening.Source.VOICE_TEST,
        )
        self.assertIsNotNone(row)
        self.assertEqual(row.outcome, VoiceScreening.Outcome.LIKELY)
        self.assertAlmostEqual(row.probability, 78.4)
        self.assertAlmostEqual(row.decision_threshold, 55.0)
        self.assertAlmostEqual(row.reliability_score, 0.83)
        self.assertAlmostEqual(row.outlier_rate, 0.07)
        self.assertAlmostEqual(row.feature_coverage, 91.2)
        self.assertEqual(row.age, 74)
        self.assertEqual(row.sex, "F")
        self.assertEqual(row.mmse, 22.0)
        self.assertEqual(row.transcript_word_count, 62)
        self.assertEqual(row.model_source, "voice_xgb_ensemble.pkl")
        self.assertEqual(row.warnings, ["Try a longer recording."])
        self.assertEqual(row.diagnostics, {"duration_seconds": 31.5})

    def test_transcript_text_is_never_stored(self):
        """The transcript is speech content; the model keeps only metrics."""
        payload = dict(self.result, transcript="my mother went to the store")
        VoiceScreening.record(payload, user=self.user, metadata=self.metadata)
        self.assertFalse(
            any(f.name == "transcript" for f in VoiceScreening._meta.get_fields())
        )

    def test_each_label_maps_to_its_outcome(self):
        for label, expected in [
            ("Alzheimer's Likely", VoiceScreening.Outcome.LIKELY),
            ("Alzheimer's Unlikely", VoiceScreening.Outcome.UNLIKELY),
            ("Inconclusive", VoiceScreening.Outcome.INCONCLUSIVE),
        ]:
            self.assertEqual(VoiceScreening.outcome_from_label(label), expected)

    def test_unknown_label_is_inconclusive_not_a_false_negative(self):
        """An unrecognised label must never silently read as 'Unlikely'."""
        self.assertEqual(
            VoiceScreening.outcome_from_label("something new"),
            VoiceScreening.Outcome.INCONCLUSIVE,
        )

    def test_anonymous_run_is_not_persisted(self):
        self.assertIsNone(VoiceScreening.record(self.result, user=None))
        self.assertIsNone(VoiceScreening.record(self.result, user=AnonymousUser()))
        self.assertEqual(VoiceScreening.objects.count(), 0)

    def test_storage_failure_is_not_silenced(self):
        """The UI must not claim a result exists if persistence failed."""
        broken = dict(self.result, probability="not-a-number")
        with self.assertRaises(ValueError):
            VoiceScreening.record(broken, user=self.user)

    def test_results_are_scoped_to_their_owner(self):
        VoiceScreening.record(self.result, user=self.user, metadata=self.metadata)
        self.assertEqual(VoiceScreening.objects.filter(user=self.other).count(), 0)
        self.assertEqual(VoiceScreening.objects.filter(user=self.user).count(), 1)

    def test_history_is_newest_first(self):
        for prob in (10.0, 20.0, 30.0):
            VoiceScreening.record(dict(self.result, probability=prob), user=self.user)
        probs = list(VoiceScreening.objects.filter(user=self.user).values_list("probability", flat=True))
        self.assertEqual(probs, [30.0, 20.0, 10.0])

    def test_is_conclusive(self):
        likely = VoiceScreening.record(self.result, user=self.user)
        weak = VoiceScreening.record(dict(self.result, label="Inconclusive"), user=self.user)
        self.assertTrue(likely.is_conclusive)
        self.assertFalse(weak.is_conclusive)

    def test_dashboard_surfaces_latest_screening(self):
        reviewer = make_doctor("screening-reviewer@example.com")
        run = ModelRun.objects.create(
            modality=ModelRun.Modality.VOICE,
            model_name="Test voice model",
            status=ModelRun.Status.COMPLETE,
            patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
            patient_reviewed_by=reviewer,
            patient_reviewed_at=timezone.now(),
            created_by=reviewer,
        )
        VoiceScreening.record(
            self.result, user=self.user, metadata=self.metadata, model_run=run,
        )
        self.client.force_login(self.user)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["stats"]["voice_screenings"], 1)
        self.assertIsNotNone(response.context["latest_screening"])

    def test_dashboard_does_not_leak_another_users_screening(self):
        VoiceScreening.record(self.result, user=self.other, metadata=self.metadata)
        self.client.force_login(self.user)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.context["stats"]["voice_screenings"], 0)
        self.assertIsNone(response.context["latest_screening"])


class NeuroFuseShellTests(TestCase):
    """The base_nf.html application shell and its role-aware navigation."""

    def setUp(self):
        self.patient = User.objects.create_user(
            username="pat@example.com", email="pat@example.com", password="pw-12345"
        )
        self.doctor = User.objects.create_user(
            username="doc@example.com", email="doc@example.com", password="pw-12345"
        )
        self.doctor.profile.role = UserProfile.Role.DOCTOR
        self.doctor.profile.full_name = "Nilima Shrestha"
        self.doctor.profile.save()

    def _shell(self, user, current_page="dashboard"):
        from django.template.loader import render_to_string
        from core.views import build_layout_context
        request = RequestFactory().get("/dashboard/")
        request.user = user
        ctx = build_layout_context(request, current_page)
        return render_to_string("base_nf.html", ctx, request=request)

    def _nav_labels(self, html):
        import re
        return re.findall(r'class="nf-top-link[^"]*"[^>]*>([^<]+)<', html)

    def test_patient_nav_has_no_clinical_links(self):
        patient_shell = self._shell(self.patient)
        labels = self._nav_labels(patient_shell)
        self.assertIn("Wellness", labels)
        self.assertIn("Games", labels)
        self.assertNotIn("Patients", labels)
        self.assertIn("Reports", labels)
        self.assertIn(reverse("patient_reports"), patient_shell)
        self.assertNotIn(reverse("clinical_reports"), patient_shell)
        self.assertNotIn("Analytics", labels)
        self.assertNotIn("Screening", labels)

    def test_doctor_nav_has_clinical_links(self):
        labels = self._nav_labels(self._shell(self.doctor))
        self.assertIn("Patients", labels)
        self.assertIn("Reports", labels)
        self.assertNotIn("Analytics", labels)
        self.assertIn("Schedule", labels)
        self.assertIn("Screening", labels)

    def test_add_patient_cta_is_doctor_only(self):
        # The header CTA was renamed "New Screening" -> "Add patient" in
        # c3a5085; assert on the link target too, so a future rewording
        # fails on the behaviour rather than only on the copy.
        doctor_shell = self._shell(self.doctor)
        self.assertIn("Add patient", doctor_shell)
        self.assertIn(reverse("patient_create"), doctor_shell)
        patient_shell = self._shell(self.patient)
        self.assertNotIn("Add patient", patient_shell)
        self.assertNotIn(reverse("patient_create"), patient_shell)

    def test_current_page_is_marked_active(self):
        html = self._shell(self.patient, current_page="wellness")
        self.assertIn('aria-current="page"', html)
        import re
        active = re.findall(r'class="nf-top-link is-active"[^>]*[^>]*>([^<]+)<', html)
        self.assertEqual(active, ["Wellness"])

    def test_shell_renders_no_unresolved_template_syntax(self):
        for user in (self.patient, self.doctor):
            html = self._shell(user)
            self.assertNotIn("{{", html)
            self.assertNotIn("{%", html)

    def test_shell_loads_no_third_party_assets(self):
        """Health-data pages must not phone out to a CDN."""
        import re
        html = self._shell(self.doctor)
        self.assertEqual(re.findall(r'https?://[^/"\']+', html), [])

    def test_initials_come_from_the_profile_name(self):
        self.assertIn(">NS<", self._shell(self.doctor))

    def test_initials_fall_back_to_email_without_a_name(self):
        self.assertIn(">PA<", self._shell(self.patient))

    def test_nav_urls_all_resolve(self):
        """A nav entry pointing at a missing route would 500 every page."""
        from core.views import NF_DOCTOR_NAV, NF_PATIENT_NAV
        for item in NF_DOCTOR_NAV + NF_PATIENT_NAV:
            reverse(item["url_name"])


class AppointmentVisibilityTests(TestCase):
    """Appointments must not leak between accounts."""

    def setUp(self):
        self.alice = User.objects.create_user(
            username="alice@example.com", email="alice@example.com", password="pw-12345"
        )
        self.bob = User.objects.create_user(
            username="bob@example.com", email="bob@example.com", password="pw-12345"
        )
        self.doc = User.objects.create_user(
            username="doc2@example.com", email="doc2@example.com", password="pw-12345"
        )
        self.doc.profile.role = UserProfile.Role.DOCTOR
        self.doc.profile.save()

        self.alice_appt = Appointment.objects.create(
            user=self.alice, doctor=self.doc,
            patient_name="Alice Adams", email="alice@example.com",
            doctor_name="Dr Sharma",
            appointment_date=timezone.localdate() + datetime.timedelta(days=3),
            appointment_time=datetime.time(10, 0),
            time_window=Appointment.TimeWindow.MORNING,
        )

    def test_a_patient_cannot_see_another_patients_appointment(self):
        from core.views import visible_appointments
        self.assertNotIn(self.alice_appt, visible_appointments(self.bob))
        self.assertIn(self.alice_appt, visible_appointments(self.alice))

    def test_appointments_page_does_not_leak_other_patients(self):
        self.client.force_login(self.bob)
        response = self.client.get(reverse("appointments"))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Alice Adams")

    def test_dashboard_count_excludes_other_patients(self):
        self.client.force_login(self.bob)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.context["stats"]["upcoming_appointments"], 0)

    def test_the_booked_clinician_can_see_it(self):
        from core.views import visible_appointments
        self.assertIn(self.alice_appt, visible_appointments(self.doc))

    def test_an_uninvolved_clinician_cannot(self):
        other_doc = User.objects.create_user(
            username="doc3@example.com", email="doc3@example.com", password="pw-12345"
        )
        other_doc.profile.role = UserProfile.Role.DOCTOR
        other_doc.profile.save()
        from core.views import visible_appointments
        self.assertNotIn(self.alice_appt, visible_appointments(other_doc))


class PatientDashboardPortTests(TestCase):
    """The six patient pages now render through base_nf.html."""

    PORTED = ["dashboard", "reminders", "appointments", "wellness", "games"]

    def setUp(self):
        self.user = User.objects.create_user(
            username="port@example.com", email="port@example.com", password="pw-12345"
        )
        self.client.force_login(self.user)

    def test_every_ported_page_uses_the_shell(self):
        for name in self.PORTED:
            with self.subTest(page=name):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, 'class="nf-top"')

    def test_no_ported_page_loads_a_third_party_asset(self):
        """Pages showing health data must not phone out to a CDN."""
        import re
        for name in self.PORTED:
            with self.subTest(page=name):
                html = self.client.get(reverse(name)).content.decode()
                self.assertEqual(re.findall(r'https?://[^/"\']+', html), [])

    def test_no_ported_page_leaks_template_syntax(self):
        import re
        for name in self.PORTED:
            with self.subTest(page=name):
                html = self.client.get(reverse(name)).content.decode()
                self.assertEqual(re.findall(r"\{\{|\{%", html), [])

    def test_wellness_asks_for_glasses_not_litres(self):
        """The model stores hydration_glasses; the label must not say litres."""
        response = self.client.get(reverse("wellness"))
        self.assertContains(response, "Hydration (glasses)")
        self.assertNotContains(response, "Hydration (L)")

    def test_wellness_mood_options_are_the_model_choices(self):
        import re
        html = self.client.get(reverse("wellness")).content.decode()
        posted = re.findall(r'name="mood" value="(\w+)"', html)
        self.assertEqual(posted, [c for c, _ in WellnessEntry.Mood.choices])

    def test_games_page_shows_real_aggregates(self):
        CognitiveGameResult.objects.create(
            user=self.user, game_type=CognitiveGameResult.GameType.MATCHING,
            challenge="pairs", score=80, is_successful=True,
        )
        CognitiveGameResult.objects.create(
            user=self.user, game_type=CognitiveGameResult.GameType.MATCHING,
            challenge="pairs", score=60, is_successful=False,
        )
        response = self.client.get(reverse("games"))
        self.assertEqual(response.context["total_plays"], 2)
        self.assertEqual(response.context["overall_best"], 80)
        matching = next(g for g in response.context["games_list"] if g["id"] == "matching")
        self.assertEqual(matching["plays"], 2)
        self.assertEqual(matching["best"], 80)
        self.assertEqual(matching["average"], 70)
        self.assertEqual(matching["wins"], 1)

    def test_sequence_game_aggregates_use_the_stored_value_not_the_slug(self):
        """"sequence" is the URL slug; "number_sequence" is what is stored."""
        CognitiveGameResult.objects.create(
            user=self.user, game_type=CognitiveGameResult.GameType.NUMBER_SEQUENCE,
            challenge="1 2 3", score=90, is_successful=True,
        )
        response = self.client.get(reverse("games"))
        sequence = next(g for g in response.context["games_list"] if g["id"] == "sequence")
        self.assertEqual(sequence["plays"], 1)
        self.assertEqual(sequence["best"], 90)

    def test_reminder_schedule_label_reflects_recurrence(self):
        when = timezone.make_aware(datetime.datetime(2026, 5, 2, 20, 0))
        daily = Reminder.objects.create(
            user=self.user, reminder_type=Reminder.ReminderType.MEDICINE,
            title="Evening tablet", reminder_at=when,
            recurrence=Reminder.Recurrence.DAILY,
        )
        once = Reminder.objects.create(
            user=self.user, reminder_type=Reminder.ReminderType.MEAL,
            title="Lunch", reminder_at=when,
        )
        self.assertEqual(daily.schedule_label, "Daily at 8:00 PM")
        self.assertTrue(daily.is_recurring)
        self.assertFalse(once.is_recurring)
        self.assertIn("May 2", once.schedule_label)


class ClinicianViewScopingTests(TestCase):
    """Reports, analytics and schedule must never cross clinicians.

    This is the property most likely to regress during a template port, so
    every assertion here is a negative one.
    """

    def setUp(self):
        self.doc_a = self._make_doctor("doca@example.com")
        self.doc_b = self._make_doctor("docb@example.com")

        self.a_account = User.objects.create_user(
            username="apat@example.com", email="apat@example.com", password="pw-12345"
        )
        self.a_patient = Patient.objects.create(
            doctor=self.doc_a, user=self.a_account,
            full_name="Anita Alpha", stage=Patient.Stage.EARLY_IMPAIRMENT,
        )
        self.b_patient = Patient.objects.create(
            doctor=self.doc_b, full_name="Bikash Beta", stage=Patient.Stage.NON_DEMENTED,
        )
        VoiceScreening.objects.create(
            user=self.a_account, patient=self.a_patient,
            outcome=VoiceScreening.Outcome.LIKELY, probability=77.0,
            decision_threshold=55.0,
        )

    def _make_doctor(self, email):
        user = User.objects.create_user(username=email, email=email, password="pw-12345")
        user.profile.role = UserProfile.Role.DOCTOR
        user.profile.save()
        return user

    def test_reports_show_only_your_own_patients(self):
        self.client.force_login(self.doc_a)
        response = self.client.get(reverse("clinical_reports"))
        self.assertContains(response, "Anita Alpha")
        self.assertNotContains(response, "Bikash Beta")

    def test_another_doctor_sees_none_of_those_results(self):
        self.client.force_login(self.doc_b)
        response = self.client.get(reverse("clinical_reports"))
        self.assertNotContains(response, "Anita Alpha")
        self.assertEqual(response.context["total_count"], 0)

    def test_analytics_counts_only_your_own_caseload(self):
        self.client.force_login(self.doc_a)
        response = self.client.get(reverse("clinical_analytics"))
        self.assertEqual(response.context["total"], 1)

        self.client.force_login(self.doc_b)
        response = self.client.get(reverse("clinical_analytics"))
        self.assertEqual(response.context["total"], 1)

    def test_analytics_bands_are_three_plus_pending(self):
        """Never four - the model cannot distinguish a fourth band."""
        self.client.force_login(self.doc_a)
        labels = [b["label"] for b in self.client.get(
            reverse("clinical_analytics")).context["bands"]]
        self.assertEqual(len(labels), 4)  # 3 assessments + "awaiting"
        self.assertNotIn("Very Mild", labels)
        self.assertNotIn("Mild Dementia", labels)

    def test_schedule_shows_only_appointments_booked_with_you(self):
        Appointment.objects.create(
            user=self.a_account, doctor=self.doc_a,
            patient_name="Anita Alpha", email="apat@example.com",
            doctor_name="Doc A",
            appointment_date=timezone.localdate() + datetime.timedelta(days=2),
            appointment_time=datetime.time(9, 0),
            time_window=Appointment.TimeWindow.MORNING,
        )
        self.client.force_login(self.doc_a)
        self.assertEqual(self.client.get(reverse("doctor_schedule")).context["upcoming_count"], 1)

        self.client.force_login(self.doc_b)
        self.assertEqual(self.client.get(reverse("doctor_schedule")).context["upcoming_count"], 0)

    def test_patients_cannot_reach_any_clinician_view(self):
        patient = User.objects.create_user(
            username="plain@example.com", email="plain@example.com", password="pw-12345"
        )
        self.client.force_login(patient)
        for name in ("clinical_reports", "clinical_analytics", "doctor_schedule"):
            with self.subTest(view=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 403)

    def test_clinician_pages_use_the_shell_without_third_party_assets(self):
        import re
        self.client.force_login(self.doc_a)
        for name in ("clinical_reports", "clinical_analytics", "doctor_schedule",
                     "patient_list", "patient_create"):
            with self.subTest(page=name):
                html = self.client.get(reverse(name)).content.decode()
                self.assertIn('class="nf-top"', html)
                self.assertEqual(re.findall(r'https?://[^/"\']+', html), [])
                self.assertEqual(re.findall(r"\{\{|\{%", html), [])

    def test_patient_detail_uses_the_shell(self):
        self.client.force_login(self.doc_a)
        response = self.client.get(reverse("patient_detail", args=[self.a_patient.id]))
        self.assertContains(response, 'class="nf-top"')
        self.assertContains(response, "Anita Alpha")


class WholeAppSkinTests(TestCase):
    """Every page renders on one skin, with no CDN and no template leakage.

    A missing {% load static %} in a template only fails when that template is
    actually rendered - the game_play page shipped broken because nothing
    exercised its route. This walks all of them.
    """

    ANON = ["home", "login", "signup"]
    SHARED = ["dashboard", "reminders", "appointments", "wellness", "games",
              "game_play"]
    CLINICAL = ["patient_list", "patient_create", "clinical_reports",
                "clinical_analytics", "doctor_schedule", "mri_analysis",
                "voice_test", "xgboost_screening"]

    def setUp(self):
        self.patient = User.objects.create_user(
            username="skin-p@example.com", email="skin-p@example.com", password="pw-12345"
        )
        self.doctor = User.objects.create_user(
            username="skin-d@example.com", email="skin-d@example.com", password="pw-12345"
        )
        self.doctor.profile.role = UserProfile.Role.DOCTOR
        self.doctor.profile.save()

    def _assert_clean(self, name):
        import re
        response = self.client.get(reverse(name))
        self.assertEqual(response.status_code, 200, f"{name} did not render")
        html = response.content.decode()
        self.assertEqual(re.findall(r'https?://[^/"\']+', html), [],
                         f"{name} loads a third-party asset")
        self.assertEqual(re.findall(r"\{\{|\{%", html), [],
                         f"{name} leaked template syntax")
        return html

    def test_every_anonymous_page_renders_cleanly(self):
        for name in self.ANON:
            with self.subTest(page=name):
                self._assert_clean(name)

    def test_every_signed_in_page_renders_cleanly_for_a_patient(self):
        self.client.force_login(self.patient)
        for name in self.SHARED:
            with self.subTest(page=name):
                self.assertIn('class="nf-top"', self._assert_clean(name))

    def test_every_page_renders_cleanly_for_a_doctor(self):
        self.client.force_login(self.doctor)
        for name in self.SHARED + self.CLINICAL:
            with self.subTest(page=name):
                self.assertIn('class="nf-top"', self._assert_clean(name))

    def test_patients_are_refused_every_clinical_page(self):
        self.client.force_login(self.patient)
        for name in self.CLINICAL:
            with self.subTest(page=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 403)

    def test_the_old_skin_is_gone(self):
        from django.template.loader import get_template
        from django.template import TemplateDoesNotExist
        for gone in ("base.html", "includes/navbar.html", "includes/sidebar.html",
                     "pages/signup.html"):
            with self.subTest(template=gone):
                with self.assertRaises(TemplateDoesNotExist):
                    get_template(gone)

    def test_scripts_can_still_hide_elements(self):
        """The page scripts toggle Tailwind's `hidden`; Tailwind is gone, so
        neurofuse.css must define it or wizards show every step at once."""
        from django.contrib.staticfiles import finders
        css = open(finders.find("core/css/neurofuse.css")).read()
        self.assertIn(".hidden", css)
        self.assertIn("display: none", css)


class DashboardRoleContentTests(TestCase):
    """The two dashboards must show genuinely different things.

    A clinician's landing page showing their own wellness log and game scores
    is not a clinician's landing page. These pin the split.
    """

    def setUp(self):
        self.doctor = User.objects.create_user(
            username="dash-d@example.com", email="dash-d@example.com", password="pw-12345"
        )
        self.doctor.profile.role = UserProfile.Role.DOCTOR
        self.doctor.profile.save()
        self.patient_user = User.objects.create_user(
            username="dash-p@example.com", email="dash-p@example.com", password="pw-12345"
        )
        self.record = Patient.objects.create(
            doctor=self.doctor, user=self.patient_user,
            full_name="Asha Gurung", stage=Patient.Stage.EARLY_IMPAIRMENT,
        )
        run = ModelRun.objects.create(
            patient=self.record,
            modality=ModelRun.Modality.VOICE,
            model_name="Test voice model",
            status=ModelRun.Status.COMPLETE,
            patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
            patient_reviewed_by=self.doctor,
            patient_reviewed_at=timezone.now(),
            created_by=self.doctor,
        )
        VoiceScreening.objects.create(
            user=self.patient_user, patient=self.record,
            model_run=run,
            outcome=VoiceScreening.Outcome.LIKELY,
            probability=78.4, decision_threshold=55.0,
        )

    def test_doctor_dashboard_names_their_own_patients(self):
        self.client.force_login(self.doctor)
        self.assertContains(self.client.get(reverse("dashboard")), "Asha Gurung")

    def test_doctor_dashboard_counts_the_caseload_by_band(self):
        self.client.force_login(self.doctor)
        caseload = self.client.get(reverse("dashboard")).context["caseload"]
        self.assertEqual(caseload["early"], 1)
        self.assertEqual(caseload["pending"], 0)
        self.assertEqual(caseload["severe"], 0)

    def test_doctor_dashboard_surfaces_patient_results(self):
        self.client.force_login(self.doctor)
        screenings = self.client.get(reverse("dashboard")).context["caseload"]["recent_screenings"]
        self.assertEqual(len(screenings), 1)

    def test_doctor_dashboard_does_not_show_personal_wellness_panels(self):
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("dashboard"))
        self.assertNotContains(response, "Wellness check-ins")
        self.assertNotContains(response, "Games played")

    def test_patient_dashboard_has_no_caseload(self):
        self.client.force_login(self.patient_user)
        response = self.client.get(reverse("dashboard"))
        self.assertIsNone(response.context["caseload"])
        self.assertNotContains(response, "Awaiting assessment")

    def test_patient_dashboard_shows_their_own_activity(self):
        self.client.force_login(self.patient_user)
        response = self.client.get(reverse("dashboard"))
        self.assertContains(response, "Wellness check-ins")
        self.assertContains(response, "Latest screening")
        self.assertContains(response, "78.4")

    def test_a_doctor_never_sees_another_doctors_caseload(self):
        other = User.objects.create_user(
            username="dash-d2@example.com", email="dash-d2@example.com", password="pw-12345"
        )
        other.profile.role = UserProfile.Role.DOCTOR
        other.profile.save()
        self.client.force_login(other)
        response = self.client.get(reverse("dashboard"))
        self.assertNotContains(response, "Asha Gurung")
        self.assertEqual(response.context["caseload"]["early"], 0)
        self.assertEqual(len(response.context["caseload"]["recent_screenings"]), 0)
