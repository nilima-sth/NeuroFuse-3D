"""The old voice classifier is gone; Speech measurements must keep working."""

from django.test import Client, TestCase, override_settings
from django.urls import NoReverseMatch, reverse

from .test_factories import make_doctor, make_patient, make_user

RETIRED_ROUTE_NAMES = [
    "screening_voice",
    "voice_test",
    "xgboost_screening",
    "validate_voice_sample",
    "voice_patient_clinical_context",
]
RETIRED_PATHS = [
    "/screening/voice/",
    "/test/",
    "/xgboost-screening/",
    "/xgboost-screening/validate-voice/",
    "/test/patient/1/clinical/",
]


class LegacyVoiceRemovedTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("voice-gone-doctor@example.com")
        self.patient_record = make_patient(self.doctor, name="Stage Patient", stage="early_impairment")
        self.patient_user = make_user("voice-gone-patient@example.com")

    def test_route_names_no_longer_exist(self):
        for name in RETIRED_ROUTE_NAMES:
            with self.subTest(route=name), self.assertRaises(NoReverseMatch):
                reverse(name, args=[1] if name == "voice_patient_clinical_context" else [])

    def test_retired_paths_are_not_found_for_every_kind_of_visitor(self):
        visitors = {"clinician": self.doctor, "patient": self.patient_user, "anonymous": None}
        for label, user in visitors.items():
            client = Client()
            if user:
                client.force_login(user)
            for path in RETIRED_PATHS:
                for method in (client.get, client.post):
                    with self.subTest(visitor=label, path=path, method=method.__name__):
                        self.assertEqual(method(path).status_code, 404)

    def test_pages_render_without_links_to_removed_routes(self):
        for flag in (True, False):
            with self.subTest(show_saved_voice_history=flag), override_settings(VOICE_SCREENING_ENABLED=flag):
                self.client.force_login(self.doctor)
                pages = [
                    reverse("dashboard"),
                    reverse("screening_overview"),
                    reverse("screening_processing"),
                    reverse("screening_review_queue"),
                    reverse("mri_analysis"),
                    reverse("patient_detail", args=[self.patient_record.id]),
                ]
                for url in pages:
                    response = self.client.get(url)
                    self.assertEqual(response.status_code, 200, url)
                    for path in RETIRED_PATHS[:4]:
                        self.assertNotContains(response, path, msg_prefix=url)

    def test_patient_home_renders(self):
        self.client.force_login(self.patient_user)
        self.assertEqual(self.client.get(reverse("patient_dashboard")).status_code, 200)

    def test_speech_measurements_page_is_still_available_to_the_assigned_clinician(self):
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("voice_biomarker_assessments", args=[self.patient_record.id]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Speech measurements")
