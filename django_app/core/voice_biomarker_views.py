from django.contrib import messages
from django.conf import settings
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from .models import AuditEvent, VoiceBiomarkerAssessment
from .services.voice_biomarkers import (
    COOKIE_JAR_PROMPT_ID, METHOD_VERSION, SYNTHETIC_DEMO_PROMPT_ID,
    clinician_explanation, comparison_summary, display_measurements,
)
from .views import doctor_patients, doctor_required, render_page
from .voice_biomarker_forms import VoiceBiomarkerForm


@never_cache
@doctor_required
@require_http_methods(["GET", "POST"])
def voice_biomarker_assessments(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    allow_demo = settings.DEBUG and patient.is_demo
    form = VoiceBiomarkerForm(request.POST or None, request.FILES or None, allow_demo=allow_demo)
    if request.method == "POST" and form.is_valid():
        is_demo = bool(form.cleaned_data.get("demo_recording"))
        measurements = {**form.measurements, "demo_recording": True} if is_demo else form.measurements
        prompt_id = SYNTHETIC_DEMO_PROMPT_ID if is_demo else COOKIE_JAR_PROMPT_ID
        with transaction.atomic():
            assessment = VoiceBiomarkerAssessment.objects.create(
                patient=patient, created_by=request.user, task_reference=prompt_id,
                language=form.cleaned_data["language"], method_version=METHOD_VERSION,
                measurements=measurements, quality_flags=form.quality_flags,
                comparison_conditions_confirmed=form.cleaned_data["comparison_conditions_confirmed"],
            )
            AuditEvent.objects.create(
                actor=request.user, event_type="voice_biomarkers_created", object_type="VoiceBiomarkerAssessment",
                object_id=str(assessment.pk), metadata={"patient_id": patient.pk,
                                                     "consent_confirmed": bool(form.cleaned_data.get("consent_confirmed")),
                                                     "single_speaker_confirmed": bool(form.cleaned_data.get("single_speaker_confirmed")),
                                                     "demo_recording": is_demo,
                                                     "picture_prompt_id": None if is_demo else COOKIE_JAR_PROMPT_ID,
                                                     "method_version": METHOD_VERSION},
            )
        messages.success(request, "Synthetic demo measurements saved." if is_demo else
                         "Voice measurements saved. The source audio and transcript were not retained.")
        return redirect("voice_biomarker_assessments", patient_id=patient.pk)
    assessments = list(patient.voice_biomarker_assessments.select_related("created_by")[:20])
    latest = assessments[0] if assessments else None
    previous = assessments[1] if len(assessments) > 1 else None
    return render_page(request, "pages/voice_biomarkers.html", "patients", {
        "patient": patient, "form": form, "assessments": assessments, "latest": latest, "previous": previous,
        "picture_prompt_id": COOKIE_JAR_PROMPT_ID,
        "synthetic_demo_prompt_id": SYNTHETIC_DEMO_PROMPT_ID,
        "allow_demo": allow_demo,
        "measurement_rows": display_measurements(latest.measurements) if latest else [],
        "clinician_notes": clinician_explanation(latest.measurements, latest.quality_flags) if latest else [],
        "history_rows": [{"assessment": item, "measurements": display_measurements(item.measurements)} for item in assessments],
        "summary_sentences": comparison_summary(latest, previous) if latest else [],
    })
