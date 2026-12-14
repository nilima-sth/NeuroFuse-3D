"""Patient-visible model outputs require explicit clinician sign-off."""

from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .models import AuditEvent, EvaluationCase, ModelRun, MRICase, Report, VoiceScreening
from .test_factories import make_doctor, make_patient, make_user


@override_settings(VOICE_SCREENING_ENABLED=True)
class ModelResultReleaseTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("release-doctor@example.com")
        self.other_doctor = make_doctor("release-other@example.com")
        self.patient_user = make_user("release-patient@example.com")
        self.patient = make_patient(
            self.doctor,
            "Release Patient",
            user=self.patient_user,
        )
        self.evaluation = EvaluationCase.objects.create(
            patient=self.patient,
            primary_clinician=self.doctor,
            status=EvaluationCase.Status.REVIEW,
        )
        self.mri_run = self._run(ModelRun.Modality.MRI, "MRI release model")
        self.mri_case = MRICase.objects.create(
            user=self.doctor,
            patient=self.patient,
            evaluation_case=self.evaluation,
            model_run=self.mri_run,
            scan_reference="RELEASE-MRI-001",
            scan_date=timezone.localdate(),
            scan_file="mri_scans/release.nii.gz",
            status=MRICase.Status.COMPLETE,
            assessment_level=MRICase.AssessmentLevel.EARLY_IMPAIRMENT,
            probabilities={"Early_Impairment": 0.8},
        )
        self.voice_run = self._run(ModelRun.Modality.VOICE, "Voice release model")
        self.voice_screening = VoiceScreening.objects.create(
            user=self.doctor,
            patient=self.patient,
            evaluation_case=self.evaluation,
            model_run=self.voice_run,
            outcome=VoiceScreening.Outcome.UNLIKELY,
            probability=24.0,
            decision_threshold=50.0,
        )
        self.signed_report = Report.objects.create(
            patient=self.patient,
            evaluation_case=self.evaluation,
            clinician=self.doctor,
            status=Report.Status.SIGNED,
            report_type="MRI assessment review",
            interpretation="Clinician reviewed the MRI evidence in clinical context.",
            signed_at=timezone.now(),
        )

    def _run(self, modality, name, status=ModelRun.Status.COMPLETE):
        return ModelRun.objects.create(
            evaluation_case=self.evaluation,
            patient=self.patient,
            modality=modality,
            model_name=name,
            status=status,
            created_by=self.doctor,
            finished_at=timezone.now() if status == ModelRun.Status.COMPLETE else None,
        )

    def _release(self, run, action="release", note="Clinically reviewed."):
        self.client.force_login(self.doctor)
        return self.client.post(
            reverse("model_run_patient_release", args=[run.pk]),
            {"action": action, "review_note": note},
        )

    def test_unreviewed_mri_and_voice_results_are_hidden_from_patient(self):
        self.client.force_login(self.patient_user)

        reports = self.client.get(reverse("patient_reports"))
        dashboard = self.client.get(reverse("patient_dashboard"))

        self.assertNotContains(reports, "RELEASE-MRI-001")
        self.assertNotContains(reports, "24.0% probability")
        self.assertNotContains(dashboard, "Alzheimer&#x27;s Unlikely")

    def test_assigned_clinician_can_release_mri_with_audit_event(self):
        response = self._release(self.mri_run)

        self.assertRedirects(response, reverse("mri_case_detail", args=[self.mri_case.pk]))
        self.mri_run.refresh_from_db()
        self.assertEqual(
            self.mri_run.patient_review_status,
            ModelRun.PatientReviewStatus.RELEASED,
        )
        self.assertEqual(self.mri_run.patient_reviewed_by, self.doctor)
        self.assertIsNotNone(self.mri_run.patient_reviewed_at)
        self.assertEqual(self.mri_run.patient_review_note, "Clinically reviewed.")
        self.assertTrue(AuditEvent.objects.filter(
            actor=self.doctor,
            event_type="model_result_released",
            object_type="ModelRun",
            object_id=str(self.mri_run.pk),
        ).exists())

        self.client.force_login(self.patient_user)
        reports = self.client.get(reverse("patient_reports"))
        self.assertContains(reports, "RELEASE-MRI-001")
        self.assertContains(reports, "Early Impairment")
        self.assertNotContains(reports, reverse("mri_case_detail", args=[self.mri_case.pk]))

    def test_mri_release_requires_a_signed_clinician_report(self):
        self.signed_report.delete()

        response = self._release(self.mri_run)

        self.assertRedirects(response, reverse("mri_case_detail", args=[self.mri_case.pk]))
        self.mri_run.refresh_from_db()
        self.assertEqual(
            self.mri_run.patient_review_status,
            ModelRun.PatientReviewStatus.PENDING,
        )
        self.assertFalse(AuditEvent.objects.filter(
            event_type="model_result_released",
            object_id=str(self.mri_run.pk),
        ).exists())

    def test_mri_page_renders_report_template_and_locks_release(self):
        self.signed_report.delete()
        self.client.force_login(self.doctor)

        response = self.client.get(reverse("mri_case_detail", args=[self.mri_case.pk]))

        self.assertContains(response, "MRI review report")
        self.assertContains(response, 'name="interpretation"')
        self.assertContains(response, "Release is locked until a signed clinician report")
        self.assertContains(response, 'value="release" disabled')

    def test_clinician_can_fill_mri_report_template_on_result_page(self):
        self.signed_report.delete()
        self.client.force_login(self.doctor)

        response = self.client.post(
            reverse("mri_case_detail", args=[self.mri_case.pk]),
            {
                "report_action": "save",
                "report_type": "MRI assessment review",
                "clinical_summary": "Progressive memory concern reported by family.",
                "findings": "Reviewed structural MRI model evidence and source scan.",
                "interpretation": "Pattern may support impairment but is not diagnostic.",
                "limitations": "Small research cohort and no external validation.",
                "recommendations": "Correlate with cognitive testing.",
                "follow_up": "Review in three months.",
            },
        )

        self.assertRedirects(response, reverse("mri_case_detail", args=[self.mri_case.pk]))
        report = Report.objects.get(evaluation_case=self.evaluation)
        self.assertEqual(report.status, Report.Status.DRAFT)
        self.assertEqual(report.clinician, self.doctor)
        self.assertEqual(report.interpretation, "Pattern may support impairment but is not diagnostic.")

    def test_released_voice_result_appears_on_patient_pages(self):
        self._release(self.voice_run)
        self.client.force_login(self.patient_user)

        reports = self.client.get(reverse("patient_reports"))
        dashboard = self.client.get(reverse("patient_dashboard"))

        self.assertContains(reports, "24.0% probability")
        self.assertContains(dashboard, "Alzheimer&#x27;s Unlikely")

    def test_withholding_a_released_result_removes_patient_access(self):
        self._release(self.mri_run)
        self._release(self.mri_run, action="withhold", note="Needs further review.")
        self.client.force_login(self.patient_user)

        self.assertNotContains(self.client.get(reverse("patient_reports")), "RELEASE-MRI-001")
        self.mri_run.refresh_from_db()
        self.assertEqual(
            self.mri_run.patient_review_status,
            ModelRun.PatientReviewStatus.WITHHELD,
        )
        self.assertTrue(AuditEvent.objects.filter(
            event_type="model_result_withheld",
            object_id=str(self.mri_run.pk),
        ).exists())


    def test_released_report_opens_with_full_signed_content_for_linked_patient(self):
        url = reverse("patient_report_detail", args=[self.signed_report.pk])
        self.client.force_login(self.patient_user)
        self.assertEqual(self.client.get(url).status_code, 404)
        self._release(self.mri_run)
        self.mri_run.refresh_from_db()
        self.assertEqual(self.mri_run.output_payload["released_report_id"], self.signed_report.pk)
        self.client.force_login(self.patient_user)
        self.assertContains(self.client.get(reverse("patient_reports")), url)
        response = self.client.get(url)
        self.assertContains(response, self.signed_report.interpretation)
        self.assertContains(response, "Print report")
        self.assertIn("no-store", response["Cache-Control"])
        self.assertNotContains(response, "Sign report")
        self.assertEqual(self.client.post(url, {"interpretation": "changed"}).status_code, 405)
        other = make_user("other-report-reader@example.com")
        self.client.force_login(other)
        self.assertEqual(self.client.get(url).status_code, 404)
        self._release(self.mri_run, action="withhold")
        self.client.force_login(self.patient_user)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertNotContains(self.client.get(reverse("patient_reports")), url)

    def test_new_signed_version_is_not_visible_until_explicitly_released(self):
        self._release(self.mri_run)
        newer = Report.objects.create(patient=self.patient, evaluation_case=self.evaluation,
                                      clinician=self.doctor, status=Report.Status.SIGNED,
                                      version=2, interpretation="Not released yet.", signed_at=timezone.now())
        self.client.force_login(self.patient_user)
        self.assertEqual(self.client.get(reverse("patient_report_detail", args=[newer.pk])).status_code, 404)
        self.assertNotContains(self.client.get(reverse("patient_reports")), reverse("patient_report_detail", args=[newer.pk]))

    def test_existing_release_without_report_pointer_uses_report_signed_at_release(self):
        self._release(self.mri_run)
        self.mri_run.refresh_from_db()
        self.mri_run.output_payload.pop("released_report_id")
        self.mri_run.save(update_fields=["output_payload"])
        self.client.force_login(self.patient_user)
        self.assertContains(self.client.get(reverse("patient_report_detail", args=[self.signed_report.pk])),
                            self.signed_report.interpretation)

    def test_other_clinician_cannot_release_result(self):
        self.client.force_login(self.other_doctor)

        response = self.client.post(
            reverse("model_run_patient_release", args=[self.mri_run.pk]),
            {"action": "release"},
        )

        self.assertEqual(response.status_code, 404)
        self.mri_run.refresh_from_db()
        self.assertEqual(
            self.mri_run.patient_review_status,
            ModelRun.PatientReviewStatus.PENDING,
        )

    def test_incomplete_run_cannot_be_released(self):
        processing = self._run(
            ModelRun.Modality.MRI,
            "Processing model",
            status=ModelRun.Status.PROCESSING,
        )

        self._release(processing)

        processing.refresh_from_db()
        self.assertEqual(
            processing.patient_review_status,
            ModelRun.PatientReviewStatus.PENDING,
        )
        self.assertFalse(AuditEvent.objects.filter(
            object_type="ModelRun",
            object_id=str(processing.pk),
        ).exists())

    def test_unlinked_patient_account_cannot_see_another_users_unlinked_result(self):
        unlinked_patient = make_user("unlinked-release-patient@example.com")
        run = ModelRun.objects.create(
            modality=ModelRun.Modality.VOICE,
            model_name="Other user's voice model",
            status=ModelRun.Status.COMPLETE,
            patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
            patient_reviewed_by=self.other_doctor,
            patient_reviewed_at=timezone.now(),
            created_by=self.other_doctor,
        )
        VoiceScreening.objects.create(
            user=self.other_doctor,
            model_run=run,
            outcome=VoiceScreening.Outcome.LIKELY,
            probability=91.0,
            decision_threshold=50.0,
        )

        self.client.force_login(unlinked_patient)
        dashboard = self.client.get(reverse("patient_dashboard"))

        self.assertNotContains(dashboard, "91.0")
        self.assertIsNone(dashboard.context["latest_screening"])
        self.assertEqual(dashboard.context["stats"]["voice_screenings"], 0)
