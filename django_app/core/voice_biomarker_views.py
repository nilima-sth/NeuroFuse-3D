from django.contrib import messages
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from .models import AuditEvent, VoiceBiomarkerAssessment
from .services.voice_biomarkers import METHOD_VERSION, comparison_summary, display_measurements
from .views import doctor_patients, doctor_required, render_page
from .voice_biomarker_forms import VoiceBiomarkerForm


@never_cache
@doctor_required
@require_http_methods(["GET", "POST"])
def voice_biomarker_assessments(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    form = VoiceBiomarkerForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        with transaction.atomic():
            assessment = VoiceBiomarkerAssessment.objects.create(
                patient=patient, created_by=request.user, task_reference=form.cleaned_data["task_reference"],
                language=form.cleaned_data["language"], method_version=METHOD_VERSION,
                measurements=form.measurements, quality_flags=form.quality_flags,
                comparison_conditions_confirmed=form.cleaned_data["comparison_conditions_confirmed"],
            )
            AuditEvent.objects.create(
                actor=request.user, event_type="voice_biomarkers_created", object_type="VoiceBiomarkerAssessment",
                object_id=str(assessment.pk), metadata={"patient_id": patient.pk, "consent_confirmed": True,
                                                     "single_speaker_confirmed": True, "method_version": METHOD_VERSION},
            )
        messages.success(request, "Voice measurements saved. The source audio and transcript were not retained.")
        return redirect("voice_biomarker_assessments", patient_id=patient.pk)
    assessments = list(patient.voice_biomarker_assessments.select_related("created_by")[:20])
    latest = assessments[0] if assessments else None
    previous = assessments[1] if len(assessments) > 1 else None
    return render_page(request, "pages/voice_biomarkers.html", "patients", {
        "patient": patient, "form": form, "assessments": assessments, "latest": latest, "previous": previous,
        "measurement_rows": display_measurements(latest.measurements) if latest else [],
        "history_rows": [{"assessment": item, "measurements": display_measurements(item.measurements)} for item in assessments],
        "summary_sentences": comparison_summary(latest, previous) if latest else [],
    })
