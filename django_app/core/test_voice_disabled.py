from django.test import TestCase, override_settings
from django.urls import reverse

from .test_factories import make_doctor, make_patient, make_user


@override_settings(VOICE_SCREENING_ENABLED=False)
class VoiceDisabledTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("voice-off-doctor@example.com")
        make_patient(self.doctor, name="Stage Patient", stage="early_impairment")
        self.patient = make_user("voice-off-patient@example.com")

    def test_voice_routes_redirect(self):
        self.client.force_login(self.doctor)
        for name in ["screening_voice", "voice_test", "xgboost_screening"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)

    def test_validate_voice_endpoint_is_gone(self):
        self.client.force_login(self.doctor)
        response = self.client.post(reverse("validate_voice_sample"))
        self.assertEqual(response.status_code, 410)

    def test_screening_pages_render_without_voice_links(self):
        self.client.force_login(self.doctor)
        for name in ["screening_overview", "screening_processing", "screening_review_queue"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)
            self.assertNotContains(response, reverse("screening_voice"))

    def test_doctor_home_and_patient_page_render(self):
        self.client.force_login(self.doctor)
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 200)
        patient_id = self.doctor.patients.first().id
        self.assertEqual(self.client.get(reverse("patient_detail", args=[patient_id])).status_code, 200)

    def test_patient_home_renders(self):
        self.client.force_login(self.patient)
        self.assertEqual(self.client.get(reverse("patient_dashboard")).status_code, 200)
