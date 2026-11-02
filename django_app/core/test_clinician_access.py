"""Regression coverage for the clinician-only HTTP boundary."""

from django.test import TestCase
from django.urls import reverse

from .models import MRICase
from .test_factories import make_user


class PatientClinicianRouteDenialTests(TestCase):
    """A patient must be rejected before any clinical object is resolved."""

    GET_ROUTES = (
        ("screening_overview", ()),
        ("screening_mri", ()),
        ("screening_voice", ()),
        ("voice_test", ()),
        ("xgboost_screening", ()),
        ("screening_processing", ()),
        ("screening_review_queue", ()),
        ("patient_list", ()),
        ("patient_create", ()),
        ("patient_detail", (999_999,)),
        ("patient_edit", (999_999,)),
        ("patient_timeline", (999_999,)),
        ("cognitive_assessment_create", (999_999,)),
        ("report_create", (999_999,)),
        ("evaluation_review", (999_999,)),
        ("clinical_reports", ()),
        ("report_detail", (999_999,)),
        ("report_pdf", (999_999,)),
        ("clinical_analytics", ()),
        ("doctor_schedule", ()),
        ("mri_analysis", ()),
        ("mri_case_detail", (999_999,)),
        ("mri_case_status", (999_999,)),
        ("mri_pending_cases", ()),
        ("mri_scan_clinical_context", ()),
        ("mri_patient_clinical_context", (999_999,)),
        ("voice_patient_clinical_context", (999_999,)),
        ("protected_media", ("mri_scans/missing.nii",)),
    )

    POST_ROUTES = (
        ("report_sign", (999_999,)),
        ("appointment_status_update", (999_999,)),
        ("model_run_patient_release", (999_999,)),
    )

    def setUp(self):
        self.patient_user = make_user("route-patient@example.com")
        self.client.force_login(self.patient_user)

    def test_patient_is_denied_every_clinician_get_route(self):
        for name, args in self.GET_ROUTES:
            with self.subTest(route=name):
                response = self.client.get(reverse(name, args=args))
                self.assertEqual(response.status_code, 403)

    def test_patient_is_denied_every_clinician_post_route(self):
        for name, args in self.POST_ROUTES:
            with self.subTest(route=name):
                response = self.client.post(reverse(name, args=args))
                self.assertEqual(response.status_code, 403)

    def test_patient_cannot_create_mri_case_through_legacy_route(self):
        response = self.client.post(
            reverse("mri_analysis"),
            {"scan_reference": "PATIENT-BYPASS", "scan_date": "2026-11-02"},
        )

        self.assertEqual(response.status_code, 403)
        self.assertFalse(MRICase.objects.filter(scan_reference="PATIENT-BYPASS").exists())
