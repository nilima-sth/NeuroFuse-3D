"""Small domain helpers for keeping assessments inside an evaluation case."""

from django.utils import timezone

from core.models import EvaluationCase, Patient


def active_evaluation_case(patient, clinician):
    """Return the current open case, creating an assessment case when needed.

    Assessment pages must be usable without forcing a clinician through a long
    intake form first. The case remains explicitly incomplete and can be
    expanded later from the patient workspace.
    """
    if not patient or not clinician:
        return None
    open_statuses = [
        EvaluationCase.Status.DRAFT,
        EvaluationCase.Status.INTAKE,
        EvaluationCase.Status.ASSESSMENT,
        EvaluationCase.Status.INVESTIGATIONS,
        EvaluationCase.Status.REVIEW,
    ]
    case = (
        EvaluationCase.objects.filter(
            patient=patient,
            primary_clinician=clinician,
            status__in=open_statuses,
        )
        .order_by("-updated_at", "-pk")
        .first()
    )
    if case:
        return case
    return EvaluationCase.objects.create(
        patient=patient,
        primary_clinician=clinician,
        status=EvaluationCase.Status.ASSESSMENT,
        opened_at=timezone.now(),
    )


def patient_for_clinician(patient, clinician):
    """Return a patient only when the clinician owns the assignment."""
    if not patient or not clinician:
        return None
    if patient.doctor_id != clinician.pk:
        return None
    return patient
