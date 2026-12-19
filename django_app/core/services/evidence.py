"""Derived clinical evidence for patient timelines, reports, and review queues."""

from datetime import datetime, time

from django.urls import reverse
from django.utils import timezone

from core.models import (
    Appointment,
    CognitiveAssessment,
    EvaluationCase,
    FunctionalAssessment,
    MRICase,
    Report,
    VoiceScreening,
    WellnessEntry,
)


def _as_datetime(value):
    if isinstance(value, datetime):
        return value
    value = value or timezone.localdate()
    return timezone.make_aware(datetime.combine(value, time.min))


def _cognitive_concern(assessment):
    if assessment.total_score is None or not assessment.maximum_score:
        return None
    return float(assessment.total_score) / float(assessment.maximum_score) <= 0.75


def _functional_concern(assessments):
    return any(
        item.independence in {
            FunctionalAssessment.Independence.SUPPORT,
            FunctionalAssessment.Independence.DEPENDENT,
        }
        or item.changed_from_previous is True
        for item in assessments
    )


def _mri_concern(case):
    return case.assessment_level in {
        MRICase.AssessmentLevel.EARLY_IMPAIRMENT,
        MRICase.AssessmentLevel.IMPAIRED,
        MRICase.AssessmentLevel.DEMENTIA,
    }


def _voice_concern(screening):
    return screening.outcome == VoiceScreening.Outcome.LIKELY


def _voice_qc_weak(screening):
    diagnostics = screening.diagnostics or {}
    return (
        screening.outcome == VoiceScreening.Outcome.INCONCLUSIVE
        or screening.reliability_score < 0.5
        or diagnostics.get("quality_status") in {"failed", "needs_review"}
    )


def discordance_flags(evaluation_case):
    """Return explicit, deterministic review notices for one evaluation."""
    cognitive = list(evaluation_case.cognitive_assessments.all())
    functional = list(evaluation_case.functional_assessments.all())
    mri = list(evaluation_case.mri_cases.all())
    voice = list(evaluation_case.voice_screenings.all())
    flags = []

    def add(code, severity, title, explanation, modalities):
        flags.append({
            "code": code,
            "severity": severity,
            "title": title,
            "explanation": explanation,
            "modalities": modalities,
            "recommended_action": "Review the source evidence before finalizing the formulation.",
        })

    latest_cognitive = cognitive[0] if cognitive else None
    latest_mri = mri[0] if mri else None
    latest_voice = voice[0] if voice else None
    cognitive_concern = _cognitive_concern(latest_cognitive) if latest_cognitive else None
    function_concern = _functional_concern(functional)

    if not latest_cognitive:
        add(
            "missing_cognitive",
            "attention",
            "Cognitive assessment has not been recorded.",
            "Cognitive evidence is not available for this evaluation case.",
            ["cognition"],
        )
    if latest_voice and _voice_qc_weak(latest_voice):
        add(
            "voice_qc",
            "high",
            "Voice evidence requires quality review.",
            "The recording is inconclusive or below the configured reliability threshold.",
            ["voice"],
        )
    if latest_mri and _mri_concern(latest_mri) and cognitive_concern is False:
        add(
            "mri_cognitive_mismatch",
            "high",
            "MRI and cognitive evidence are not aligned.",
            "The MRI model classification suggests impairment while the recorded cognitive score is relatively preserved.",
            ["mri", "cognition"],
        )
    if latest_mri and latest_voice and _mri_concern(latest_mri) != _voice_concern(latest_voice):
        add(
            "modality_discordance",
            "high",
            "MRI and voice evidence are discordant.",
            "The available modality outputs point in different broad directions and should not be averaged automatically.",
            ["mri", "voice"],
        )
    if function_concern and cognitive_concern is False:
        add(
            "functional_mismatch",
            "attention",
            "Functional history needs clinician review.",
            "Functional change is recorded while the latest available cognitive score is relatively preserved.",
            ["function", "cognition"],
        )
    return flags


def evidence_state(evaluation_case):
    flags = discordance_flags(evaluation_case)
    has_mri = evaluation_case.mri_cases.filter(status=MRICase.Status.COMPLETE).exists()
    has_voice = evaluation_case.voice_screenings.exists()
    has_cognitive = evaluation_case.cognitive_assessments.exists()
    available = sum([has_mri, has_voice, has_cognitive])
    if not available:
        return "insufficient", "Insufficient evidence", flags
    if flags:
        return "review", "Review recommended", flags
    if available >= 2:
        return "aligned", "Aligned evidence", flags
    return "mixed", "Mixed evidence", flags


def report_model_evidence(evaluation_case):
    """Return model outputs included in the clinician-authored report."""
    return {
        "mri": list(evaluation_case.mri_cases.select_related("model_run").all()),
        "voice": list(evaluation_case.voice_screenings.select_related("model_run").all()),
    }


def patient_timeline(patient):
    """Build factual clinical events, separate from audit events."""
    events = []

    for case in patient.evaluation_cases.select_related("primary_clinician").all():
        events.append({
            "at": case.opened_at or case.created_at,
            "kind": "evaluation",
            "label": "Evaluation case",
            "title": case.get_status_display(),
            "summary": case.presenting_concern or "Evaluation episode opened.",
            "source": case.primary_clinician.get_full_name() or case.primary_clinician.username,
            "url": reverse("patient_detail", args=[patient.pk]),
        })

        for assessment in case.cognitive_assessments.select_related("administered_by").all():
            score = "Score not recorded"
            if assessment.total_score is not None:
                score = f"{assessment.total_score:g}"
                if assessment.maximum_score:
                    score += f" / {assessment.maximum_score:g}"
            events.append({
                "at": assessment.assessment_date,
                "kind": "cognitive",
                "label": "Cognitive assessment",
                "title": assessment.assessment_name,
                "summary": score,
                "source": assessment.administered_by.get_full_name() or assessment.administered_by.username,
                "url": reverse("patient_detail", args=[patient.pk]),
            })

        for functional in case.functional_assessments.all():
            events.append({
                "at": functional.assessed_at,
                "kind": "function",
                "label": "Functional assessment",
                "title": functional.domain.replace("_", " ").title(),
                "summary": functional.get_independence_display(),
                "source": functional.informant_source or "Clinician record",
                "url": reverse("patient_detail", args=[patient.pk]),
            })

        for scan in case.mri_cases.all():
            events.append({
                "at": scan.scan_date,
                "kind": "mri",
                "label": "MRI study",
                "title": scan.scan_reference,
                "summary": scan.get_assessment_level_display() or scan.get_status_display(),
                "source": "NeuroFuse MRI model",
                "url": reverse("mri_case_detail", args=[scan.pk]),
            })

        for screening in case.voice_screenings.all():
            events.append({
                "at": screening.created_at,
                "kind": "voice",
                "label": "Voice assessment",
                "title": screening.get_outcome_display(),
                "summary": f"Reliability {screening.reliability_score:.2f}",
                "source": "NeuroFuse voice model",
                "url": reverse("patient_detail", args=[patient.pk]),
            })

        review = getattr(case, "clinical_review", None)
        if review:
            events.append({
                "at": review.reviewed_at or review.updated_at,
                "kind": "review",
                "label": "Clinical review",
                "title": review.get_status_display(),
                "summary": review.cognitive_functional_status or "Clinician formulation recorded.",
                "source": review.reviewer.get_full_name() or review.reviewer.username,
                "url": reverse("patient_detail", args=[patient.pk]),
            })

    for report in patient.reports.select_related("clinician").all():
        events.append({
            "at": report.updated_at,
            "kind": "report",
            "label": "Clinical report",
            "title": report.report_type,
            "summary": report.get_status_display(),
            "source": report.clinician.get_full_name() or report.clinician.username,
            "url": reverse("report_detail", args=[report.pk]),
        })

    for appointment in Appointment.objects.filter(patient=patient).select_related("doctor").all():
        events.append({
            "at": appointment.appointment_date,
            "kind": "appointment",
            "label": "Appointment",
            "title": appointment.get_status_display(),
            "summary": appointment.doctor_name or "Scheduled clinic visit",
            "source": appointment.doctor.get_full_name() if appointment.doctor_id else "Clinic schedule",
            "url": reverse("doctor_schedule") if appointment.doctor_id else reverse("appointments"),
        })

    if patient.user_id:
        for entry in WellnessEntry.objects.filter(user_id=patient.user_id):
            events.append({
                "at": entry.entry_date,
                "kind": "wellness",
                "label": "Wellness check-in",
                "title": entry.get_mood_display(),
                "summary": f"Wellness score {entry.wellness_score}/100",
                "source": "Patient check-in",
                "url": reverse("patient_detail", args=[patient.pk]) + "?section=wellness",
            })

    return sorted(events, key=lambda event: _as_datetime(event["at"]), reverse=True)
