from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import (
    ClinicalReview,
    CognitiveAssessment,
    EvaluationCase,
    MRICase,
    ModelRun,
    Report,
    UserProfile,
)
from .services.evaluations import active_evaluation_case
from .services.model_inputs import encode_sex_for_mri, encode_sex_for_voice
from .test_factories import make_doctor, make_patient, make_user

User = get_user_model()


class ClinicalDomainTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("domain-doctor@example.com")
        self.patient = make_patient(self.doctor, name="Domain Patient")

    def test_active_case_is_reused_and_preserves_workflow_state(self):
        first = active_evaluation_case(self.patient, self.doctor)
        first.status = EvaluationCase.Status.INTAKE
        first.save(update_fields=["status", "updated_at"])

        second = active_evaluation_case(self.patient, self.doctor)

        self.assertEqual(first.pk, second.pk)
        self.assertEqual(second.status, EvaluationCase.Status.INTAKE)

    def test_model_specific_sex_encoding_does_not_change_clinical_value(self):
        self.assertEqual(encode_sex_for_mri("male"), 1.0)
        self.assertEqual(encode_sex_for_mri("female"), 2.0)
        self.assertEqual(encode_sex_for_voice("male"), 0.0)
        self.assertEqual(encode_sex_for_voice("female"), 1.0)
        self.assertIsNone(encode_sex_for_mri("unknown"))

    def test_clinical_records_and_model_run_are_linked(self):
        case = active_evaluation_case(self.patient, self.doctor)
        cognitive = CognitiveAssessment.objects.create(
            patient=self.patient,
            evaluation_case=case,
            assessment_name="Cognitive screening score",
            assessment_date="2026-08-23",
            administered_by=self.doctor,
            total_score=21,
            maximum_score=30,
        )
        run = ModelRun.objects.create(
            patient=self.patient,
            evaluation_case=case,
            modality=ModelRun.Modality.VOICE,
            model_name="Test voice model",
            input_snapshot={"mmse": cognitive.total_score},
            output_payload={"label": "Inconclusive"},
            created_by=self.doctor,
            status=ModelRun.Status.COMPLETE,
        )
        review = ClinicalReview.objects.create(
            evaluation_case=case,
            reviewer=self.doctor,
            evidence_summary="Model evidence requires clinician review.",
        )

        self.assertEqual(case.cognitive_assessments.get(), cognitive)
        self.assertEqual(case.model_runs.get(), run)
        self.assertEqual(case.clinical_review, review)

    def test_signed_report_cannot_be_mutated_in_place(self):
        case = active_evaluation_case(self.patient, self.doctor)
        report = Report.objects.create(
            patient=self.patient,
            evaluation_case=case,
            clinician=self.doctor,
            status=Report.Status.SIGNED,
            signed_at=timezone.now(),
            interpretation="Reviewed evidence.",
        )

        report.interpretation = "Changed after signing."
        with self.assertRaises(ValidationError):
            report.save()

    def test_canonical_screening_routes_are_clinician_only(self):
        patient_user = make_user("domain-patient@example.com")
        self.client.force_login(patient_user)
        self.assertEqual(self.client.get(reverse("screening_mri")).status_code, 403)
        self.assertEqual(self.client.get(reverse("screening_voice")).status_code, 403)

        self.client.force_login(self.doctor)
        self.assertEqual(self.client.get(reverse("screening_overview")).status_code, 200)

    def test_patient_record_and_timeline_render_clinical_events(self):
        case = active_evaluation_case(self.patient, self.doctor)
        CognitiveAssessment.objects.create(
            patient=self.patient,
            evaluation_case=case,
            assessment_name="Cognitive score",
            assessment_date="2026-08-18",
            administered_by=self.doctor,
            total_score=21,
            maximum_score=30,
        )
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("patient_detail", args=[self.patient.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Cognitive score")
        timeline = self.client.get(reverse("patient_timeline", args=[self.patient.pk]))
        self.assertEqual(timeline.status_code, 200)
        self.assertContains(timeline, "Cognitive assessment")

    def test_review_queue_flags_missing_cognition_and_links_to_patient(self):
        case = active_evaluation_case(self.patient, self.doctor)
        MRICase.objects.create(
            patient=self.patient,
            evaluation_case=case,
            user=self.doctor,
            scan_reference="BOARD-MRI-1",
            scan_date="2026-08-18",
            scan_file="mri_scans/board.nii.gz",
            status=MRICase.Status.COMPLETE,
            assessment_level=MRICase.AssessmentLevel.EARLY_IMPAIRMENT,
        )
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("screening_review_queue"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Cognitive assessment has not been recorded")
        self.assertContains(response, reverse("patient_detail", args=[self.patient.pk]))
        self.assertNotContains(response, f"/evaluations/{case.pk}/review/")

    def test_report_detail_can_be_opened_and_signed_only_with_interpretation(self):
        case = active_evaluation_case(self.patient, self.doctor)
        report = Report.objects.create(
            patient=self.patient,
            evaluation_case=case,
            clinician=self.doctor,
            interpretation="Clinician interpretation.",
        )
        self.client.force_login(self.doctor)
        response = self.client.get(reverse("report_detail", args=[report.pk]))
        self.assertEqual(response.status_code, 200)
        signed = self.client.post(reverse("report_sign", args=[report.pk]))
        self.assertRedirects(signed, reverse("report_detail", args=[report.pk]))
        report.refresh_from_db()
        self.assertEqual(report.status, Report.Status.SIGNED)

    def test_report_pdf_renders_for_the_owning_clinician(self):
        # Nothing exercised this route, which is how a missing reportlab
        # dependency stayed invisible: the import is function-local, so the
        # failure only surfaces on a real request.
        case = active_evaluation_case(self.patient, self.doctor)
        report = Report.objects.create(
            patient=self.patient,
            evaluation_case=case,
            clinician=self.doctor,
            interpretation="Clinician interpretation.",
        )
        self.client.force_login(self.doctor)

        response = self.client.get(reverse("report_pdf", args=[report.pk]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertTrue(response.content.startswith(b"%PDF-"))

    def test_report_pdf_is_not_readable_by_another_clinician(self):
        case = active_evaluation_case(self.patient, self.doctor)
        report = Report.objects.create(
            patient=self.patient,
            evaluation_case=case,
            clinician=self.doctor,
            interpretation="Clinician interpretation.",
        )
        other = make_doctor("other-clinician@example.com")
        self.client.force_login(other)

        response = self.client.get(reverse("report_pdf", args=[report.pk]))

        # 404 rather than 403: the response must not confirm the id exists.
        self.assertEqual(response.status_code, 404)
