import datetime

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import (
    Appointment,
    DoctorProfile,
    EvaluationCase,
    MRICase,
    ModelRun,
    Report,
    VoiceScreening,
)
from .test_factories import make_doctor, make_patient, make_user


class PatientAppointmentDoctorListTests(TestCase):
    def setUp(self):
        self.patient_user = make_user("patient-booking@example.com")
        self.doctor = make_doctor("doctor-open@example.com")
        self.busy_doctor = make_doctor("doctor-busy@example.com")
        DoctorProfile.objects.create(
            user=self.doctor,
            display_name="Dr Open",
            specialty="Neurology",
            accepting_patients=True,
            weekdays=[(timezone.localdate() + datetime.timedelta(days=1)).weekday()],
            windows=[Appointment.TimeWindow.MORNING],
        )
        DoctorProfile.objects.create(
            user=self.busy_doctor,
            display_name="Dr Busy",
            specialty="Memory clinic",
            accepting_patients=False,
            weekdays=[(timezone.localdate() + datetime.timedelta(days=1)).weekday()],
            windows=[Appointment.TimeWindow.MORNING],
        )
        Appointment.objects.create(
            user=make_user("other-booking@example.com"),
            doctor=self.busy_doctor,
            patient_name="Already Booked",
            email="booked@example.com",
            appointment_date=timezone.localdate() + datetime.timedelta(days=1),
            appointment_time=datetime.time(9, 0),
            time_window=Appointment.TimeWindow.MORNING,
        )
        self.client.force_login(self.patient_user)

    def test_booking_step_shows_only_available_doctors(self):
        response = self.client.post(
            reverse("appointments"),
            {
                "booking_step": "1",
                "patient_name": "Booking Patient",
                "email": "patient-booking@example.com",
                "appointment_date": (timezone.localdate() + datetime.timedelta(days=1)).isoformat(),
                "time_window": Appointment.TimeWindow.MORNING,
                "notes": "Demo visit",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Dr Open")
        self.assertNotContains(response, "Dr Busy")
        doctor_names = [doctor["name"] for doctor in response.context["available_doctors"]]
        self.assertIn("Dr Open", doctor_names)
        self.assertNotIn("Dr Busy", doctor_names)

    def test_cancelled_future_appointment_is_not_upcoming_for_patient(self):
        future_date = timezone.localdate() + datetime.timedelta(days=2)
        active = Appointment.objects.create(
            user=self.patient_user,
            doctor=self.doctor,
            patient_name="Active Visit",
            email="patient-booking@example.com",
            doctor_name="Dr Open",
            appointment_date=future_date,
            appointment_time=datetime.time(14, 0),
            time_window=Appointment.TimeWindow.AFTERNOON,
            status=Appointment.Status.CONFIRMED,
        )
        cancelled = Appointment.objects.create(
            user=self.patient_user,
            doctor=self.doctor,
            patient_name="Cancelled Visit",
            email="patient-booking@example.com",
            doctor_name="Dr Open",
            appointment_date=future_date + datetime.timedelta(days=1),
            appointment_time=datetime.time(19, 0),
            time_window=Appointment.TimeWindow.EVENING,
            status=Appointment.Status.CANCELLED,
        )

        dashboard = self.client.get(reverse("patient_dashboard"))
        appointments = self.client.get(reverse("appointments"))

        self.assertEqual(list(dashboard.context["upcoming_appointments"]), [active])
        self.assertEqual(list(appointments.context["upcoming_appointments"]), [active])
        self.assertIn(active, dashboard.context["upcoming_appointments"])
        self.assertNotIn(cancelled, dashboard.context["upcoming_appointments"])
        self.assertIn(active, appointments.context["upcoming_appointments"])
        self.assertNotIn(cancelled, appointments.context["upcoming_appointments"])


class PatientReportsTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("patient-reports-doctor@example.com")
        self.patient_user = make_user("patient-reports@example.com")
        self.patient = make_patient(self.doctor, "Report Patient", user=self.patient_user)
        self.case = EvaluationCase.objects.create(
            patient=self.patient,
            primary_clinician=self.doctor,
            status=EvaluationCase.Status.REVIEW,
        )
        self.client.force_login(self.patient_user)

    def test_patient_reports_show_their_mri_voice_and_signed_reports(self):
        mri_run = ModelRun.objects.create(
            evaluation_case=self.case,
            patient=self.patient,
            modality=ModelRun.Modality.MRI,
            model_name="MRI model",
            status=ModelRun.Status.COMPLETE,
            patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
            patient_reviewed_by=self.doctor,
            patient_reviewed_at=timezone.now(),
            created_by=self.doctor,
        )
        own_mri = MRICase.objects.create(
            patient=self.patient,
            evaluation_case=self.case,
            user=self.doctor,
            scan_reference="OWN-MRI-001",
            scan_date=timezone.localdate(),
            scan_file="mri_scans/own.nii.gz",
            status=MRICase.Status.COMPLETE,
            assessment_level=MRICase.AssessmentLevel.EARLY_IMPAIRMENT,
            probabilities={"Non_Demented": 0.2, "Early_Impairment": 0.7, "Dementia": 0.1},
            model_run=mri_run,
        )
        voice_run = ModelRun.objects.create(
            evaluation_case=self.case,
            patient=self.patient,
            modality=ModelRun.Modality.VOICE,
            model_name="Voice model",
            status=ModelRun.Status.COMPLETE,
            patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
            patient_reviewed_by=self.doctor,
            patient_reviewed_at=timezone.now(),
            created_by=self.doctor,
        )
        VoiceScreening.objects.create(
            user=self.doctor,
            patient=self.patient,
            evaluation_case=self.case,
            outcome=VoiceScreening.Outcome.UNLIKELY,
            probability=35.0,
            decision_threshold=50.0,
            reliability_score=1.0,
            feature_coverage=100.0,
            transcript_word_count=173,
            model_run=voice_run,
        )
        Report.objects.create(
            patient=self.patient,
            evaluation_case=self.case,
            clinician=self.doctor,
            status=Report.Status.SIGNED,
            interpretation="Clinician signed interpretation.",
            signed_at=mri_run.patient_reviewed_at,
        )
        Report.objects.create(
            patient=self.patient,
            evaluation_case=self.case,
            clinician=self.doctor,
            version=2,
            status=Report.Status.DRAFT,
            interpretation="Draft should stay private.",
        )
        other_patient = make_patient(self.doctor, "Other Report Patient")
        MRICase.objects.create(
            patient=other_patient,
            user=self.doctor,
            scan_reference="OTHER-MRI-001",
            scan_date=timezone.localdate(),
            scan_file="mri_scans/other.nii.gz",
            status=MRICase.Status.COMPLETE,
            assessment_level=MRICase.AssessmentLevel.DEMENTIA,
        )

        response = self.client.get(reverse("patient_reports"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Report Patient")
        self.assertContains(response, "OWN-MRI-001")
        self.assertContains(response, "Early Impairment")
        self.assertContains(response, "Alzheimer&#x27;s Unlikely")
        self.assertContains(response, "35.0% probability")
        self.assertContains(response, "Cognitive evaluation")
        self.assertNotContains(response, "Draft should stay private")
        self.assertNotContains(response, "OTHER-MRI-001")
        self.assertNotContains(response, reverse("mri_case_detail", args=[own_mri.pk]))

    def test_patient_reports_are_in_patient_navigation(self):
        response = self.client.get(reverse("patient_dashboard"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("patient_reports"))
        self.assertContains(response, "Reports")

    def test_doctors_are_redirected_to_clinical_reports(self):
        self.client.force_login(self.doctor)

        response = self.client.get(reverse("patient_reports"))

        self.assertRedirects(response, reverse("clinical_reports"))
