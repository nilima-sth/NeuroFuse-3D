import logging
import uuid
from datetime import datetime, time, timedelta
from functools import wraps
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.paginator import Paginator
from django.db import IntegrityError, transaction
from django.db.models import Avg, Count, Max, Q
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_GET, require_POST

from .chatbot import (
    answer_faq,
    ensure_welcome_message,
    get_care_profile,
    handle_chat_message,
    handle_quick_action,
    log_bot_message,
    normalize_text,
    summarize_memory_score,
)
from .diagnostics import (
    predict_voice,
)
from ml.voice.cohort import (  # noqa: E402
    CohortUnavailable,
    predict_cohort_case,
)
from .errors import record_processing_error
from .forms import (
    AppointmentDoctorChoiceForm,
    AppointmentForm,
    AppointmentRequestStepOneForm,
    AppointmentStatusForm,
    CareProfileForm,
    ClinicalReviewForm,
    CognitiveAssessmentForm,
    DoctorVisitForm,
    EmailLoginForm,
    HealthNoteForm,
    MRICaseForm,
    MRIReviewReportForm,
    PatientRecordForm,
    PatientSignupForm,
    QuestionnaireScreeningForm,
    ReminderForm,
    ReportForm,
    VoiceOnlyTestForm,
    WellnessEntryForm,
)
from .models import (
    Appointment,
    AuditEvent,
    CareAlert,
    ChatMessage,
    ClinicalReview,
    ClinicalFeatureSnapshot,
    CognitiveAssessment,
    CognitiveGameResult,
    DoctorProfile,
    DoctorVisit,
    EvaluationCase,
    HealthNote,
    InferenceJob,
    MemoryTestResult,
    MRICase,
    ModelRun,
    Patient,
    Report,
    Reminder,
    UserProfile,
    VoiceScreening,
    WellnessEntry,
)
from .services.access import accessible_mri_cases, is_approved_doctor
from .services.assistant import CLINICIAN_WELCOME, answer_clinician
from .services.nudges import build_nudges
from .services.model_inputs import canonical_sex, encode_sex_for_voice
from .templatetags.nf_humanize import humanize_transcript_source
from .services.jobs import enqueue_mri_prediction
from .services.evaluations import active_evaluation_case
from .services.evidence import build_evidence_board, discordance_flags, patient_timeline
from .validators import validate_voice_upload

logger = logging.getLogger(__name__)


PUBLIC_NAV_ITEMS = [
    {"label": "Home", "url_name": "home"},
]

PRIVATE_NAV_ITEMS = [
    {"label": "Dashboard", "url_name": "dashboard"},
    {"label": "Reminders", "url_name": "reminders"},
    {"label": "Appointments", "url_name": "appointments"},
    {"label": "Wellness", "url_name": "wellness"},
]

# ---------------------------------------------------------------------------
# NeuroFuse shell navigation
#
# Drives templates/base_nf.html. Icons are Font Awesome names (the only icon
# family the design uses). Doctors and patients get genuinely different nav,
# but hiding a link is presentation only - every clinical view is guarded by
# @doctor_required independently.
# ---------------------------------------------------------------------------
NF_PATIENT_NAV = [
    {"label": "My dashboard", "icon": "fa-gauge", "url_name": "patient_dashboard"},
    {"label": "Reminders", "icon": "fa-bell", "url_name": "reminders"},
    {"label": "Appointments", "icon": "fa-calendar-check", "url_name": "appointments"},
    {"label": "Reports", "icon": "fa-file-medical", "url_name": "patient_reports"},
    {"label": "Wellness", "icon": "fa-heart-pulse", "url_name": "wellness"},
    {"label": "Games", "icon": "fa-puzzle-piece", "url_name": "games"},
]

NF_DOCTOR_NAV = [
    {"label": "Dashboard", "icon": "fa-gauge", "url_name": "dashboard"},
    {"label": "Patients", "icon": "fa-users", "url_name": "patient_list"},
    {"label": "Screening", "icon": "fa-cloud-arrow-up", "url_name": "screening_overview"},
    {"label": "Reports", "icon": "fa-file-medical", "url_name": "clinical_reports"},
    {"label": "Schedule", "icon": "fa-calendar-days", "url_name": "doctor_schedule"},
]


def nf_nav_for(user):
    """Navigation for the signed-in user's role."""
    return NF_DOCTOR_NAV if is_doctor(user) else NF_PATIENT_NAV


def user_initials(user):
    """Two-letter avatar label, e.g. 'ND'. Falls back to the email."""
    profile = getattr(user, "profile", None)
    name = (getattr(profile, "full_name", "") or user.get_full_name() or "").strip()
    if name:
        parts = [p for p in name.split() if p]
        if len(parts) >= 2:
            return (parts[0][0] + parts[-1][0]).upper()
        return parts[0][:2].upper()
    return (user.email or user.username or "?")[:2].upper()


PRIVATE_SIDEBAR_ITEMS = [
    {"label": "Overview", "icon": "dashboard", "url_name": "dashboard"},
    {"label": "Reminders", "icon": "alarm", "url_name": "reminders"},
    {"label": "Scheduling", "icon": "calendar_month", "url_name": "appointments"},
    {"label": "Wellness", "icon": "favorite", "url_name": "wellness"},
    {"label": "Games", "icon": "sports_esports", "url_name": "games"},
]

# Shown in addition to PRIVATE_SIDEBAR_ITEMS, for clinicians only. Hiding the
# link is presentation, not access control - the views are guarded separately.
DOCTOR_SIDEBAR_ITEMS = [
    {"label": "Patients", "icon": "groups", "url_name": "patient_list"},
]

BRAND_FEATURES = [
    {"icon": "fa-brain", "label": "Integrated 3D MRI structural analysis"},
    {"icon": "fa-bell", "label": "Reminders, nudges, and daily routines"},
    {"icon": "fa-chart-line", "label": "Clinical & cognitive score tracking"},
    {"icon": "fa-folder-open", "label": "Automated longitudinal patient records"},
]

ASSISTANT_DISCLAIMER = (
    "Safety note: this assistant supports routines, reminders, and memory tracking. "
    "It is not an official medical diagnosis tool."
)

CLINICAL_ASSISTANT_FALLBACK = (
    "I could not find anything about that in your patient records. Try a patient's "
    "name, a stage such as 'early impairment', or a topic such as 'MRI findings'."
)

PUBLIC_ASSISTANT_LOCK_MESSAGE = (
    "Please log in to save reminders, appointments, doctor notes, health history, and caregiver alerts."
)

PRIVATE_ASSISTANT_ACTIONS = [
    {"id": "reminder_help", "label": "Set Reminder", "icon": "fa-bell"},
    {"id": "show_reminders", "label": "See Reminders", "icon": "fa-list-check"},
    {"id": "appointment_help", "label": "Set Appointment", "icon": "fa-calendar-check"},
    {"id": "doctor_checkin", "label": "Doctor Help", "icon": "fa-user-doctor"},
    {"id": "navigation_help", "label": "Navigation Help", "icon": "fa-map-location-dot"},
    {"id": "orientation", "label": "Memory Check", "icon": "fa-brain"},
]

PUBLIC_ASSISTANT_ACTIONS = [
    {"id": "public_alzheimer", "label": "What Is Alzheimer's?", "icon": "fa-book-medical"},
    {"id": "public_symptoms", "label": "Early Symptoms", "icon": "fa-brain"},
    {"id": "public_warning", "label": "Warning Signs", "icon": "fa-triangle-exclamation"},
    {"id": "public_doctor", "label": "When To See A Doctor", "icon": "fa-stethoscope"},
    {"id": "public_login", "label": "Unlock Care Tools", "icon": "fa-right-to-bracket"},
]

PUBLIC_ACTION_RESPONSES = {
    "public_alzheimer": (
        "Alzheimer's disease is a brain disorder that gradually affects memory, thinking, and daily activities. "
        "This public assistant can explain the condition, while the logged-in care workspace can store reminders and care history."
    ),
    "public_symptoms": (
        "Early symptoms often include frequent forgetfulness, repeating questions, confusion about dates or places, "
        "difficulty following routines, and mood or behaviour changes."
    ),
    "public_warning": (
        "Warning signs include getting lost in familiar places, missing medicine regularly, trouble finding words, "
        "sudden confusion, and safety concerns during daily tasks."
    ),
    "public_doctor": (
        "A doctor visit is important when forgetfulness becomes frequent, confusion increases, safety is affected, "
        "or family members notice clear changes over days or weeks."
    ),
    "public_login": PUBLIC_ASSISTANT_LOCK_MESSAGE,
    "public_mri": (
        "MRI-based screening uses a brain scan (T1w .nii/.nii.gz) together with optional clinical details "
        "to estimate a severity category. It's available in the logged-in care workspace under MRI Analysis."
    ),
}

ACTION_LABELS = {item["id"]: item["label"] for item in PRIVATE_ASSISTANT_ACTIONS}
PUBLIC_CHAT_SESSION_KEY = "memory_assistant_public_messages"

APPOINTMENT_TIME_DEFAULTS = {
    Appointment.TimeWindow.MORNING: time(9, 0),
    Appointment.TimeWindow.AFTERNOON: time(14, 0),
    Appointment.TimeWindow.EVENING: time(19, 0),
}

ACTIVE_APPOINTMENT_STATUSES = [
    Appointment.Status.PENDING,
    Appointment.Status.CONFIRMED,
]

DAILY_ENCOURAGEMENTS = [
    "One gentle step at a time. Today can still hold calm moments and small wins.",
    "You are doing meaningful work today, even in the quiet routines.",
    "A steady day is a good day. Keep going with patience and care.",
    "Small acts of support matter. What you do today truly counts.",
    "There is strength in consistency. Today is a fresh chance to care well.",
    "Even a simple, peaceful routine can be a beautiful success today.",
]

# The doctor directory used to be a hardcoded list here. It now lives in the
# DoctorProfile table (seeded by migration 0008), so an appointment can point
# at a real clinician account instead of storing their name as text.

AUTH_FIELD_CLASS = (
    "mt-2 w-full rounded-xl border border-outline-variant/40 "
    "bg-surface-container-low px-4 py-3 text-sm text-on-surface "
    "placeholder:text-on-surface-variant focus:border-primary "
    "focus:outline-none focus:ring-2 focus:ring-primary/20"
)

QUESTIONNAIRE_SECTIONS = [
    {
        "title": "Personal Profile",
        "description": "Use the same coded fields the lifestyle model was trained on.",
        "fields": ["age", "gender", "ethnicity", "education_level", "height_cm", "weight_kg"],
    },
    {
        "title": "Daily Habits",
        "description": "These inputs mirror the lifestyle dataset ranges.",
        "fields": ["smoking", "alcohol_consumption", "physical_activity", "diet_quality", "sleep_quality"],
    },
    {
        "title": "Medical History",
        "description": "Cardiovascular, metabolic, and injury indicators used by the screening model.",
        "fields": [
            "family_history_alzheimers",
            "cardiovascular_disease",
            "diabetes",
            "depression",
            "head_injury",
            "hypertension",
            "systolic_bp",
            "diastolic_bp",
            "cholesterol_total",
            "cholesterol_ldl",
            "cholesterol_hdl",
            "cholesterol_triglycerides",
        ],
    },
    {
        "title": "Cognitive Signs",
        "description": "Functional and symptom measures that line up with the training data.",
        "fields": [
            "mmse",
            "functional_assessment",
            "memory_complaints",
            "behavioral_problems",
            "adl",
            "confusion",
            "disorientation",
            "personality_changes",
            "difficulty_completing_tasks",
            "forgetfulness",
        ],
    },
    {
        "title": "Voice Sample",
        "description": "The final step captures audio and runs the same preprocessing and ensemble voice model used in the standalone prototype.",
        "fields": ["voice_sample", "transcript"],
    },
]



def build_layout_context(request, current_page):
    if request.user.is_authenticated:
        header_actions = [{"label": "Logout", "url_name": "logout", "variant": "primary"}]
        sidebar_items = list(PRIVATE_SIDEBAR_ITEMS)
        if is_doctor(request.user):
            sidebar_items += DOCTOR_SIDEBAR_ITEMS
        return {
            "nav_items": PRIVATE_NAV_ITEMS,
            "nf_nav": nf_nav_for(request.user),
            "nf_initials": user_initials(request.user),
            "nf_is_doctor": is_doctor(request.user),
            "sidebar_items": sidebar_items,
            "header_actions": header_actions,
            "home_target_url_name": role_home_url_name(request.user),
            "show_sidebar": True,
            "current_page": current_page,
            "voice_enabled": settings.VOICE_SCREENING_ENABLED,
        }

    header_actions = []
    if current_page != "login":
        header_actions.append({"label": "Login", "url_name": "login", "variant": "secondary"})
    if current_page != "signup":
        header_actions.append({"label": "Create Account", "url_name": "signup", "variant": "primary"})

    return {
        "nav_items": PUBLIC_NAV_ITEMS,
        "sidebar_items": [],
        "header_actions": header_actions,
        "home_target_url_name": "home",
        "show_sidebar": False,
        "current_page": current_page,
        "voice_enabled": settings.VOICE_SCREENING_ENABLED,
    }


def render_page(request, template_name, current_page, extra_context=None):
    context = build_layout_context(request, current_page)
    if extra_context:
        context.update(extra_context)
    return render(request, template_name, context)


def style_auth_form(form):
    for field in form.fields.values():
        field.widget.attrs["class"] = AUTH_FIELD_CLASS
    return form


# --- Role helpers ---------------------------------------------------------
#
# The role always comes from the database (UserProfile.role). The role tiles on
# the sign-in page are presentation only - a value posted by the browser must
# never influence what a user can reach.

def get_role(user):
    if not user.is_authenticated:
        return None
    profile = getattr(user, "profile", None)
    return profile.role if profile else UserProfile.Role.PATIENT


def is_doctor(user):
    return is_approved_doctor(user)


def role_home_url_name(user):
    """Where a user lands after signing in."""
    return "dashboard" if is_doctor(user) else "patient_dashboard"


def doctor_required(view_func):
    """Restrict a view to clinicians.

    Applied per view, not just on the post-login redirect: without it a patient
    could reach a clinical page by typing its URL directly.
    """

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect(f"{reverse('login')}?next={request.path}")
        if not is_doctor(request.user):
            raise PermissionDenied("This page is only available to clinicians.")
        return view_func(request, *args, **kwargs)

    return _wrapped


def voice_feature_enabled(view_func):
    """Block a voice-only view while VOICE_SCREENING_ENABLED is off."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not settings.VOICE_SCREENING_ENABLED:
            if request.method == "POST" or request.headers.get("x-requested-with") == "XMLHttpRequest":
                return JsonResponse({"ok": False, "error": "Voice screening has been retired."}, status=410)
            messages.info(request, "Voice screening has been retired from NeuroFuse.")
            return redirect(role_home_url_name(request.user) if request.user.is_authenticated else "home")
        return view_func(request, *args, **kwargs)

    return _wrapped


def combine_local_datetime(date_value, time_value):
    scheduled = datetime.combine(date_value, time_value)
    if timezone.is_naive(scheduled):
        return timezone.make_aware(scheduled, timezone.get_current_timezone())
    return scheduled


def sync_appointment_reminder(appointment, user=None):
    reminder_time = appointment.appointment_time or APPOINTMENT_TIME_DEFAULTS[appointment.time_window]
    reminder_at = combine_local_datetime(appointment.appointment_date, reminder_time)
    Reminder.objects.create(
        user=user,
        reminder_type=Reminder.ReminderType.APPOINTMENT,
        title=f"Doctor appointment for {appointment.patient_name}",
        reminder_at=reminder_at,
        notes=appointment.notes,
    )


def get_daily_encouragement():
    today = timezone.localdate()
    return DAILY_ENCOURAGEMENTS[today.toordinal() % len(DAILY_ENCOURAGEMENTS)]


def get_available_doctors_for_slot(date_value=None, time_window=None):
    """Clinicians shown in the patient booking flow.

    Returns dicts (not model instances) so the shape stays the same as the old
    hardcoded list - templates and the booking flow read `name`, `specialty`,
    `photo`.
    """
    doctors = []
    for profile in DoctorProfile.objects.select_related("user").filter(accepting_patients=True):
        if date_value is not None and time_window is not None:
            if not profile.is_available_on(date_value, time_window):
                continue
        doctors.append({
            "id": profile.user_id,
            "name": profile.display_name,
            "specialty": profile.specialty,
            "hospital": profile.hospital,
            "photo": profile.photo,
        })
    return doctors


def get_doctor_user_by_name(name):
    """Resolve a display name chosen in the booking flow back to the account."""
    profile = DoctorProfile.objects.select_related("user").filter(
        display_name__iexact=(name or "").strip()
    ).first()
    return profile.user if profile else None


def get_booking_payload(data):
    return {
        "patient_name": data.get("patient_name", ""),
        "email": data.get("email", ""),
        "appointment_date": data.get("appointment_date", ""),
        "time_window": data.get("time_window", ""),
        "notes": data.get("notes", ""),
    }


def format_datetime_local(value):
    if not value:
        return ""
    return timezone.localtime(value).strftime("%Y-%m-%dT%H:%M")


def serialize_message(message):
    return {
        "id": message.pk,
        "role": message.role,
        "category": message.category,
        "message": message.message,
        "time_label": timezone.localtime(message.created_at).strftime("%I:%M %p"),
        "created_label": timezone.localtime(message.created_at).strftime("%b %d, %Y %I:%M %p"),
    }


def serialize_reminder(reminder):
    return {
        "id": reminder.pk,
        "title": reminder.title,
        "reminder_type": reminder.reminder_type,
        "reminder_type_label": reminder.get_reminder_type_display(),
        "reminder_at": format_datetime_local(reminder.reminder_at),
        "time_label": timezone.localtime(reminder.reminder_at).strftime("%b %d, %Y %I:%M %p"),
        "notes": reminder.notes,
        "is_completed": reminder.is_completed,
    }


def serialize_appointment(appointment):
    time_label = (
        appointment.appointment_time.strftime("%I:%M %p")
        if appointment.appointment_time
        else appointment.get_time_window_display()
    )
    return {
        "id": appointment.pk,
        "patient_name": appointment.patient_name,
        "email": appointment.email,
        "doctor_name": appointment.doctor_name,
        "appointment_date": appointment.appointment_date.isoformat(),
        "appointment_date_label": appointment.appointment_date.strftime("%b %d, %Y"),
        "appointment_time": appointment.appointment_time.strftime("%H:%M") if appointment.appointment_time else "",
        "time_label": time_label,
        "time_window": appointment.time_window,
        "time_window_label": appointment.get_time_window_display(),
        "status": appointment.status,
        "status_label": appointment.get_status_display(),
        "notes": appointment.notes,
    }


def serialize_doctor_visit(visit):
    next_checkup_label = (
        timezone.localtime(visit.next_checkup).strftime("%b %d, %Y %I:%M %p")
        if visit.next_checkup
        else "Not scheduled"
    )
    return {
        "id": visit.pk,
        "visit_date": visit.visit_date.isoformat(),
        "visit_date_label": visit.visit_date.strftime("%b %d, %Y"),
        "visited": visit.visited,
        "doctor_name": visit.doctor_name,
        "advice": visit.advice,
        "next_checkup": format_datetime_local(visit.next_checkup),
        "next_checkup_label": next_checkup_label,
        "notes": visit.notes,
    }


def serialize_alert(alert):
    return {
        "id": alert.pk,
        "alert_type": alert.alert_type,
        "alert_type_label": alert.get_alert_type_display(),
        "message": alert.message,
        "is_active": alert.is_active,
        "created_label": timezone.localtime(alert.created_at).strftime("%b %d, %Y %I:%M %p"),
    }


def serialize_health_note(note):
    return {
        "id": note.pk,
        "note_type": note.note_type,
        "note_type_label": note.get_note_type_display(),
        "title": note.title,
        "details": note.details,
        "created_label": timezone.localtime(note.created_at).strftime("%b %d, %Y %I:%M %p"),
    }


def serialize_memory_result(result):
    return {
        "id": result.pk,
        "test_type": result.test_type,
        "test_type_label": result.get_test_type_display(),
        "prompt": result.prompt,
        "user_answer": result.user_answer,
        "is_correct": result.is_correct,
        "score": result.score,
        "created_label": timezone.localtime(result.created_at).strftime("%b %d, %Y %I:%M %p"),
    }


def serialize_game_result(result):
    return {
        "id": result.pk,
        "game_type": result.game_type,
        "game_type_label": result.get_game_type_display(),
        "challenge": result.challenge,
        "user_response": result.user_response,
        "is_successful": result.is_successful,
        "score": result.score,
        "created_label": timezone.localtime(result.created_at).strftime("%b %d, %Y %I:%M %p"),
    }


def serialize_profile(profile):
    return {
        "patient_name": profile.patient_name,
        "caregiver_name": profile.caregiver_name,
        "caregiver_contact": profile.caregiver_contact,
        "family_contact_name": profile.family_contact_name,
        "family_contact": profile.family_contact,
        "doctor_name": profile.doctor_name,
        "doctor_contact": profile.doctor_contact,
        "next_checkup": format_datetime_local(profile.next_checkup),
        "doctor_advice": profile.doctor_advice,
        "home_address": profile.home_address,
        "clinic_address": profile.clinic_address,
        "hospital_address": profile.hospital_address,
        "alert_threshold": profile.alert_threshold,
        "repeated_forgetfulness_count": profile.repeated_forgetfulness_count,
        "confusion_count": profile.confusion_count,
        "repeated_question_count": profile.repeated_question_count,
    }


def empty_profile_state():
    return {
        "patient_name": "",
        "caregiver_name": "",
        "caregiver_contact": "",
        "family_contact_name": "",
        "family_contact": "",
        "doctor_name": "",
        "doctor_contact": "",
        "next_checkup": "",
        "doctor_advice": "",
        "home_address": "",
        "clinic_address": "",
        "hospital_address": "",
        "alert_threshold": 3,
        "repeated_forgetfulness_count": 0,
        "confusion_count": 0,
        "repeated_question_count": 0,
    }


def assistant_state_response(request):
    return JsonResponse({"ok": True, "state": build_assistant_state(request)})


def error_response(errors, status=400):
    return JsonResponse({"ok": False, "errors": errors}, status=status)


def form_error_response(form):
    return error_response(form.errors.get_json_data())


def assistant_login_required(view_func):
    @wraps(view_func)
    def wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return error_response(
                {"auth": ["Please log in to use reminders, appointments, doctor logs, and saved care history."]},
                status=403,
            )
        return view_func(request, *args, **kwargs)

    return wrapped


def create_public_message(role, category, message, when=None):
    now = timezone.localtime(when or timezone.now())
    return {
        "id": f"public-{role}-{int(now.timestamp() * 1000)}",
        "role": role,
        "category": category,
        "message": message,
        "time_label": now.strftime("%I:%M %p"),
        "created_label": now.strftime("%b %d, %Y %I:%M %p"),
    }


def ensure_public_messages(session):
    messages_list = session.get(PUBLIC_CHAT_SESSION_KEY)
    if messages_list:
        return messages_list

    welcome = create_public_message(
        "bot",
        "general",
        "Hello. I can explain Alzheimer's disease, early symptoms, warning signs, and how MRI scans fit into care. "
        "Log in to unlock text-based reminders, appointments, doctor follow-ups, and navigation help.",
    )
    session[PUBLIC_CHAT_SESSION_KEY] = [welcome]
    session.modified = True
    return session[PUBLIC_CHAT_SESSION_KEY]


def append_public_message(session, role, category, message):
    messages_list = ensure_public_messages(session)
    messages_list.append(create_public_message(role, category, message))
    session[PUBLIC_CHAT_SESSION_KEY] = messages_list[-30:]
    session.modified = True


def get_public_chat_response(message):
    normalized_message = normalize_text(message)
    faq_answer = answer_faq(normalized_message)
    if faq_answer:
        return faq_answer, "faq"
    if "mri" in normalized_message or "scan" in normalized_message:
        return PUBLIC_ACTION_RESPONSES["public_mri"], "faq"
    if "login" in normalized_message or "sign in" in normalized_message or "reminder" in normalized_message:
        return PUBLIC_ASSISTANT_LOCK_MESSAGE, "general"
    if "memory test" in normalized_message or "appointment" in normalized_message or "doctor advice" in normalized_message:
        return (
            "I can describe those care features now, but saving reminders, appointments, and personal health history "
            "is available only after login.",
            "general",
        )
    return (
        "I can help with Alzheimer's information, warning signs, symptoms, MRI explanation, and when to see a doctor. "
        "For personal reminders and saved care tools, please log in.",
        "general",
    )


def build_public_assistant_state(request):
    today = timezone.localdate()
    messages_list = ensure_public_messages(request.session)
    return {
        "assistant_mode": "public",
        "can_manage_care": False,
        "disclaimer": ASSISTANT_DISCLAIMER,
        "quick_actions": PUBLIC_ASSISTANT_ACTIONS,
        "profile": empty_profile_state(),
        "messages": messages_list,
        "reminders": [],
        "appointments": [],
        "doctor_visits": [],
        "alerts": [],
        "health_notes": [],
        "memory_results": [],
        "game_results": [],
        "memory_summary": {
            "scaled_score": None,
            "label": "Public information mode",
            "detail": "You can chat about Alzheimer's and MRI scans now. Log in to save memory scores, reminders, and care records.",
        },
        "today_label": today.strftime("%A, %B %d, %Y"),
        "login_url": reverse("login"),
        "dashboard_url": reverse("dashboard"),
        "lock_message": PUBLIC_ASSISTANT_LOCK_MESSAGE,
    }


def build_private_assistant_state(user):
    ensure_welcome_message(user)
    profile = get_care_profile(user)
    messages_qs = list(ChatMessage.objects.filter(user=user).order_by("-created_at", "-id")[:40])
    today = timezone.localdate()
    return {
        "assistant_mode": "private",
        "can_manage_care": True,
        "disclaimer": ASSISTANT_DISCLAIMER,
        "quick_actions": PRIVATE_ASSISTANT_ACTIONS,
        "profile": serialize_profile(profile),
        "messages": [serialize_message(message) for message in reversed(messages_qs)],
        "reminders": [serialize_reminder(reminder) for reminder in Reminder.objects.filter(user=user)[:8]],
        "appointments": [
            serialize_appointment(appointment)
            for appointment in visible_appointments(user).filter(
                appointment_date__gte=today,
                status__in=ACTIVE_APPOINTMENT_STATUSES,
            )
            .order_by("appointment_date", "appointment_time", "time_window")[:6]
        ],
        "doctor_visits": [serialize_doctor_visit(visit) for visit in DoctorVisit.objects.filter(user=user)[:5]],
        "alerts": [serialize_alert(alert) for alert in CareAlert.objects.filter(user=user, is_active=True)[:8]],
        "health_notes": [serialize_health_note(note) for note in HealthNote.objects.filter(user=user)[:6]],
        "memory_results": [serialize_memory_result(result) for result in MemoryTestResult.objects.filter(user=user)[:6]],
        "game_results": [serialize_game_result(result) for result in CognitiveGameResult.objects.filter(user=user)[:6]],
        "memory_summary": summarize_memory_score(user),
        "today_label": today.strftime("%A, %B %d, %Y"),
        "login_url": reverse("login"),
        "dashboard_url": reverse("dashboard"),
        "lock_message": "",
    }


def build_assistant_state(request):
    if request.user.is_authenticated:
        return build_private_assistant_state(request.user)
    return build_public_assistant_state(request)


def login_view(request):
    if request.user.is_authenticated:
        return redirect(role_home_url_name(request.user))

    form = EmailLoginForm(request, data=request.POST or None)
    signup_form = PatientSignupForm()
    next_url = request.POST.get("next") or request.GET.get("next")
    if next_url and not url_has_allowed_host_and_scheme(
        next_url,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        next_url = ""

    if request.method == "POST" and form.is_valid():
        user = form.get_user()
        login(request, user)
        # Destination comes from the account's role, never from the role tile
        # the browser posted.
        return redirect(next_url or reverse(role_home_url_name(user)))

    return render_page(
        request,
        "pages/login.html",
        "login",
        {
            "form": form,
            "signup_form": signup_form,
            "next_url": next_url or "",
            "active_tab": "signin",
            "brand_features": BRAND_FEATURES,
        },
    )


def signup_view(request):
    if request.user.is_authenticated:
        return redirect(role_home_url_name(request.user))

    signup_form = PatientSignupForm(request.POST or None)
    if request.method == "POST" and signup_form.is_valid():
        user = signup_form.save()
        # Several backends are configured, so name the one that applies.
        login(request, user, backend="core.auth_backends.EmailBackend")
        messages.success(request, "Welcome to NeuroFuse-3D. Your account is ready.")
        return redirect(role_home_url_name(user))

    # Sign in and create account share one template with two tabs.
    return render_page(
        request,
        "pages/login.html",
        "signup",
        {
            "form": EmailLoginForm(request),
            "signup_form": signup_form,
            "next_url": "",
            "active_tab": "create",
            "brand_features": BRAND_FEATURES,
        },
    )


@login_required(login_url="login")
@require_POST
def logout_view(request):
    logout(request)
    return redirect("home")


@login_required(login_url="login")
@require_POST
def care_help_alert(request):
    profile = get_care_profile(request.user)
    CareAlert.objects.create(
        user=request.user,
        alert_type=CareAlert.AlertType.EMERGENCY,
        message="Patient used the 'I need help' button on their dashboard.",
    )
    return JsonResponse({
        "ok": True,
        "contact_name": profile.caregiver_name or profile.family_contact_name,
        "contact_number": profile.caregiver_contact or profile.family_contact,
    })


def home(request):
    if request.user.is_authenticated:
        return redirect(role_home_url_name(request.user))
    return render_page(request, "pages/public_home.html", "home")


@login_required(login_url="login")
def dashboard(request, current_page="dashboard"):
    today = timezone.localdate()
    my_appointments = visible_appointments(request.user)
    upcoming_appointments = my_appointments.filter(
        appointment_date__gte=today,
        status__in=ACTIVE_APPOINTMENT_STATUSES,
    ).order_by("appointment_date", "appointment_time", "time_window")[:3]

    # A clinician's landing page is about their caseload, not their own
    # wellness log. Patients get the personal view; doctors get this instead.
    caseload = None
    attention_items = []
    processing_failures = []
    if is_doctor(request.user):
        patients = doctor_patients(request.user)
        linked_ids = [uid for uid in patients.values_list("user_id", flat=True) if uid]
        counts = dict(patients.values_list("stage").annotate(n=Count("id")))
        caseload = {
            "recent_patients": patients.order_by("-updated_at")[:5],
            "pending": counts.get(Patient.Stage.PENDING, 0),
            "early": counts.get(Patient.Stage.EARLY_IMPAIRMENT, 0),
            "dementia": counts.get(Patient.Stage.DEMENTIA, 0),
            "recent_screenings": VoiceScreening.objects.filter(
                Q(patient__in=patients) | Q(patient__isnull=True, user_id__in=linked_ids)
            ).select_related("patient")[:5],
            "unlinked": patients.filter(user__isnull=True).count(),
        }
        evaluation_cases = EvaluationCase.objects.filter(
            primary_clinician=request.user,
            patient__doctor=request.user,
        ).select_related("patient").prefetch_related(
            "cognitive_assessments", "functional_assessments", "mri_cases", "voice_screenings",
        )[:30]
        for case in evaluation_cases:
            board = build_evidence_board(case)
            if board["flags"] or case.status in {EvaluationCase.Status.REVIEW, EvaluationCase.Status.INVESTIGATIONS}:
                attention_items.append({
                    "patient": case.patient,
                    "case": case,
                    "reason": board["flags"][0]["title"] if board["flags"] else case.get_status_display(),
                    "state": board["state_label"],
                })
        processing_failures = InferenceJob.objects.filter(
            status=InferenceJob.Status.FAILED,
            mri_case__patient__doctor=request.user,
        ).select_related("mri_case", "mri_case__patient")[:5]
    latest_wellness = WellnessEntry.objects.filter(user=request.user).first()
    latest_game_result = CognitiveGameResult.objects.filter(user=request.user).first()
    total_patients = (
        doctor_patients(request.user).count() if is_doctor(request.user) else 0
    )
    if is_doctor(request.user):
        recent_cases = accessible_mri_cases(request.user).select_related("patient")[:5]
        latest_screening = VoiceScreening.objects.filter(user=request.user).first()
        visible_mri_count = accessible_mri_cases(request.user).count()
        visible_voice_count = VoiceScreening.objects.filter(user=request.user).count()
    else:
        patient = Patient.objects.filter(user=request.user).first()
        patient_scope = Q(patient__isnull=True, user=request.user)
        if patient is not None:
            patient_scope |= Q(patient=patient)
        released_runs = Q(
            model_run__status=ModelRun.Status.COMPLETE,
            model_run__patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
        )
        recent_cases = MRICase.objects.filter(
            patient_scope,
            released_runs,
        ).select_related("patient", "model_run")[:5]
        latest_screening = VoiceScreening.objects.filter(
            patient_scope,
            released_runs,
        ).select_related("model_run").first()
        visible_mri_count = MRICase.objects.filter(
            patient_scope,
            released_runs,
        ).count()
        visible_voice_count = VoiceScreening.objects.filter(
            patient_scope,
            released_runs,
        ).count()
    patient_nudges = [] if is_doctor(request.user) else build_nudges(request.user)

    return render_page(
        request,
        "pages/home.html",
        current_page,
        {
            "daily_message": get_daily_encouragement() if not is_doctor(request.user) else "",
            "nudges": patient_nudges,
            "today": today,
            "stats": {
                "total_patients": total_patients,
                "upcoming_appointments": my_appointments.filter(
                    appointment_date__gte=today,
                    status__in=ACTIVE_APPOINTMENT_STATUSES,
                ).count(),
                "wellness_entries": WellnessEntry.objects.filter(user=request.user).count(),
                "mri_cases": visible_mri_count,
                "voice_screenings": visible_voice_count,
            },
            "upcoming_appointments": upcoming_appointments,
            "latest_wellness": latest_wellness,
            "recent_cases": recent_cases,
            "latest_game_result": latest_game_result,
            "latest_screening": latest_screening,
            "caseload": caseload,
            "attention_items": attention_items,
            "processing_failures": processing_failures,
            "game_sessions_count": CognitiveGameResult.objects.filter(user=request.user).count(),
        },
    )


@login_required(login_url="login")
def reminders(request):
    form = ReminderForm(request.POST or None)
    form.fields["reminder_at"].widget.attrs["min"] = timezone.localtime(timezone.now()).strftime("%Y-%m-%dT%H:%M")

    if request.method == "POST" and form.is_valid():
        reminder = form.save(commit=False)
        reminder.user = request.user
        reminder.save()
        messages.success(request, "Reminder saved.")
        return redirect("reminders")

    upcoming_reminders = Reminder.objects.filter(user=request.user, is_completed=False).order_by("reminder_at")[:30]
    recent_completed = Reminder.objects.filter(user=request.user, is_completed=True).order_by("-reminder_at")[:15]

    return render_page(
        request,
        "pages/reminders.html",
        "reminders",
        {
            "reminder_form": form,
            "upcoming_reminders": upcoming_reminders,
            "recent_completed": recent_completed,
        },
    )


@login_required(login_url="login")
@require_POST
def reminder_toggle(request, reminder_id):
    reminder = get_object_or_404(Reminder, pk=reminder_id, user=request.user)
    reminder.is_completed = not reminder.is_completed
    reminder.save(update_fields=["is_completed"])
    return redirect("reminders")


@login_required(login_url="login")
@require_GET
def reminders_due(request):
    now = timezone.now()
    due_window_start = now - timedelta(days=2)
    reminders_qs = (
        Reminder.objects.filter(
            user=request.user,
            is_completed=False,
            reminder_at__lte=now,
            reminder_at__gte=due_window_start,
        )
        .order_by("reminder_at")
        .only("id", "title", "reminder_type", "reminder_at", "notes", "is_completed")
    )
    reminders_list = [serialize_reminder(reminder) for reminder in reminders_qs[:20]]
    return JsonResponse({"ok": True, "now": format_datetime_local(now), "reminders": reminders_list})


@login_required(login_url="login")
@doctor_required
def mri_analysis(request):
    form = MRICaseForm(request.POST or None, request.FILES or None, user=request.user)

    if request.method == "POST" and form.is_valid():
        case = form.save(commit=False)
        case.user = request.user
        case.patient = form.cleaned_data.get("patient")
        if case.patient is None and not is_doctor(request.user):
            case.patient = Patient.objects.filter(user=request.user).first()
        case.clinical_data = form.clinical_data()
        if case.patient and is_approved_doctor(request.user):
            case.evaluation_case = active_evaluation_case(case.patient, request.user)
            # Deliberately excludes "sex": form.clinical_data() encodes it
            # numerically for the MRI model (1.0/2.0), which is not the
            # canonical "male"/"female" string every other snapshot reader
            # expects. Only persist a clinician-confirmed canonical sex below.
            explicit_values = {
                key: value for key, value in form.clinical_data().items()
                if key in {"daddem", "momdem", "apoe", "age_at_visit", "education_years", "MMSE", "ANIMALS", "tma", "tmb", "srtfree", "srttotal", "VEG", "digsym", "asscmem", "mentcont", "DEP"}
            }
            sex_choice = form.cleaned_data.get("sex")
            if sex_choice and sex_choice != Patient.Sex.UNKNOWN:
                explicit_values["sex"] = sex_choice
            if explicit_values:
                ClinicalFeatureSnapshot.objects.update_or_create(
                    patient=case.patient,
                    source="clinician",
                    source_dataset="",
                    external_subject_id="",
                    defaults={
                        "evaluation_case": case.evaluation_case,
                        "recorded_date": case.scan_date,
                        "created_by": request.user,
                        "values": explicit_values,
                    },
                )
        demo_fixture = form.cleaned_data.get("demo_fixture")
        if demo_fixture:
            fixture_path = (settings.MRI_DEMO_FIXTURE_DIR / demo_fixture).resolve()
            fixture_root = settings.MRI_DEMO_FIXTURE_DIR.resolve()
            if fixture_path.parent != fixture_root or not fixture_path.is_file():
                form.add_error("demo_fixture", "That local demo fixture is not available.")
                return render_page(request, "pages/mri_analysis.html", "mri_analysis", {
                    "mri_form": form,
                    "cases": accessible_mri_cases(request.user).select_related("patient")[:20],
                })
            case.scan_file.name = f"mri_scans/demo/{demo_fixture}"
            case.clinical_data.update({
                "input_mode": "preprocessed_3d_fixture",
                "fixture_name": demo_fixture,
                "provenance": "Repository OASIS preprocessed 3D demo fixture; not a raw clinical upload.",
            })
        elif form.cleaned_data.get("patient_demo_fixture") and case.patient:
            # The clinician kept the scan that was automatically matched to
            # this imported OASIS demo patient (never trust a client-sent
            # path -- re-resolve it server-side from the patient's own
            # snapshot, same as the read-only preview endpoint did).
            matched_path = None
            for snapshot in case.patient.clinical_feature_snapshots.order_by("-recorded_date"):
                matched_path = _safe_demo_fixture_path((snapshot.research_metadata or {}).get("demo_mri_fixture"))
                if matched_path:
                    break
            if not matched_path:
                form.add_error(None, "The matched demo scan for this patient is no longer available. Upload a scan instead.")
                return render_page(request, "pages/mri_analysis.html", "mri_analysis", {
                    "mri_form": form,
                    "cases": accessible_mri_cases(request.user).select_related("patient")[:20],
                })
            case.scan_file.name = f"mri_scans/demo/{matched_path.name}"
            case.clinical_data.update({
                "input_mode": "preprocessed_3d_fixture",
                "fixture_name": matched_path.name,
                "fixture_path": str(matched_path),
                "provenance": "OASIS demo fixture automatically matched to this imported patient record.",
            })
        elif form.cleaned_data["inference_pipeline"] == MRICaseForm.PIPELINE_RESEARCH_128:
            case.clinical_data.update({
                "input_mode": "research_preprocessed_128",
                "provenance": (
                    "Clinician-uploaded, already-preprocessed 128³ NIfTI; frozen MRI-only "
                    "ResNet34 R4 research inference."
                ),
            })
        fusion_model = form.cleaned_data["inference_pipeline"] == MRICaseForm.PIPELINE_FUSION
        if fusion_model:
            from ml.mri.binary_fusion import MODEL_NAME, MODEL_VERSION, PIPELINE_VERSION, MODEL_SHA256, FUSION_SHA256, TRANSFORM_SHA256, CHECKPOINT_SHA256

            case.clinical_data.update({
                "scan_input_mode": case.clinical_data.get("input_mode", "uploaded"),
                "input_mode": "fusion_model",
                "fusion_version": MODEL_VERSION,
                "original_filename": (
                    getattr(form.cleaned_data.get("scan_file"), "name", "")
                    or case.clinical_data.get("fixture_name", "")
                ),
                "provenance": "Fusion Model: verified/prepared 128³ MRI plus clinical inputs including MMSE.",
            })
        case.status = MRICase.Status.PROCESSING
        case.save()

        research_128 = case.clinical_data.get("input_mode") == "research_preprocessed_128"

        case.model_run = ModelRun.objects.create(
            evaluation_case=case.evaluation_case,
            patient=case.patient,
            clinical_snapshot=(ClinicalFeatureSnapshot.objects.filter(patient=case.patient).first() if case.patient else None),
            source_dataset=(case.patient.source_dataset if case.patient else ""),
            external_subject_id=(case.patient.external_subject_id if case.patient else ""),
            input_filename=(demo_fixture or getattr(case.scan_file, "name", "")),
            modality=ModelRun.Modality.MRI,
            model_name=(MODEL_NAME if fusion_model else "MRI ResNet34 R4 research classifier" if research_128 else "NeuroFuse MRI classifier"),
            model_version=(MODEL_VERSION if fusion_model else "r4-epoch-12" if research_128 else "configured-runtime"),
            pipeline_version=(PIPELINE_VERSION if fusion_model else "research-128-preprocessed" if research_128 else "django-worker"),
            input_snapshot={
                "scan_reference": case.scan_reference,
                "scan_date": case.scan_date.isoformat(),
                "clinical_data": case.clinical_data,
                "source_dataset": case.patient.source_dataset if case.patient else "",
                "external_subject_id": case.patient.external_subject_id if case.patient else "",
                "checkpoint_sha256": (
                    list(CHECKPOINT_SHA256) if fusion_model else settings.MRI_RESEARCH_128_CHECKPOINT_SHA256 if research_128 else ""
                ),
                "clinical_features_consumed": not research_128,
                **({"fusion_sha256": FUSION_SHA256,
                    "model_manifest_sha256": MODEL_SHA256,
                    "transform_sha256": TRANSFORM_SHA256,
                    "mmse_included": True} if fusion_model else {}),
            },
            status=ModelRun.Status.QUEUED,
            created_by=request.user,
        )
        case.save(update_fields=["model_run"])

        enqueue_mri_prediction(case)
        messages.info(request, "The MRI was queued for processing. Results require clinician review.")
        return redirect("mri_case_detail", case_id=case.pk)

    cases = accessible_mri_cases(request.user).select_related("patient")[:20]

    return render_page(
        request,
        "pages/mri_analysis.html",
        "mri_analysis",
        {
            "mri_form": form,
            "cases": cases,
        },
    )


MRI_INTERNAL_CLINICAL_KEYS = {
    "input_mode", "fixture_path", "fixture_name", "provenance", "scan_input_mode", "original_filename",
}


def _signed_report_covering_mri_run(run, clinician):
    """Return a signed clinician report created after this MRI result completed."""
    if not run or not run.evaluation_case_id or not run.patient_id:
        return None
    reports = Report.objects.filter(
        patient_id=run.patient_id,
        evaluation_case_id=run.evaluation_case_id,
        clinician=clinician,
        status=Report.Status.SIGNED,
    )
    if run.finished_at:
        reports = reports.filter(signed_at__gte=run.finished_at)
    return reports.order_by("-signed_at", "-version").first()


@login_required(login_url="login")
@doctor_required
def mri_case_detail(request, case_id):
    case = get_object_or_404(accessible_mri_cases(request.user), pk=case_id)
    run = case.model_run
    signed_report = _signed_report_covering_mri_run(run, request.user)
    latest_report = None
    report_form = None
    if case.patient_id and case.evaluation_case_id:
        latest_report = Report.objects.filter(
            patient=case.patient,
            evaluation_case=case.evaluation_case,
            clinician=request.user,
        ).order_by("-version", "-updated_at").first()
        editable_report = latest_report if latest_report and latest_report.status != Report.Status.SIGNED else None
        next_version = (latest_report.version + 1) if latest_report else 1
        report_form = MRIReviewReportForm(
            request.POST or None,
            instance=editable_report,
            initial={
                "report_type": "MRI assessment review",
                "findings": case.findings_summary,
                "limitations": (
                    "AI output is research decision support, not an autonomous diagnosis. "
                    "Interpret it with clinical history, examination, cognitive testing, and other investigations."
                ),
            },
        )
        if request.method == "POST" and request.POST.get("report_action") in {"save", "ready", "open"}:
            if report_form.is_valid():
                report = report_form.save(commit=False)
                report.patient = case.patient
                report.evaluation_case = case.evaluation_case
                report.clinician = request.user
                if not report.pk:
                    report.version = next_version
                action = request.POST["report_action"]
                report.status = Report.Status.READY if action == "ready" else Report.Status.DRAFT
                report.reviewed_at = timezone.now() if action == "ready" else report.reviewed_at
                report.save()
                messages.success(request, "MRI clinician report saved.")
                if action == "open":
                    return redirect("report_detail", report_id=report.pk)
                return redirect("mri_case_detail", case_id=case.pk)
    label_map = dict(CLINICAL_SNAPSHOT_LABELS)
    clinical_inputs = [
        {"label": label_map.get(key, key), "value": "Not recorded" if value in (None, "") else value}
        for key, value in (case.clinical_data or {}).items()
        if key not in MRI_INTERNAL_CLINICAL_KEYS
    ]
    return render_page(
        request,
        "pages/mri_case_detail.html",
        "mri_analysis",
        {
            "case": case,
            "clinical_inputs": clinical_inputs,
            "report_form": report_form,
            "latest_report": latest_report,
            "signed_report": signed_report,
            "can_release_to_patient": bool(
                run and run.status == ModelRun.Status.COMPLETE and signed_report
            ),
        },
    )


@login_required(login_url="login")
@doctor_required
@require_GET
def mri_case_status(request, case_id):
    case = get_object_or_404(accessible_mri_cases(request.user), pk=case_id)
    return JsonResponse({"case_id": case.pk, "status": case.status})


@login_required(login_url="login")
@doctor_required
@require_GET
def mri_pending_cases(request):
    pending = list(
        accessible_mri_cases(request.user)
        .filter(status=MRICase.Status.PROCESSING)
        .values_list("pk", flat=True)
    )
    return JsonResponse({"pending_case_ids": pending})


# The 16 raw clinical values the MRI fusion model can use, matching
# ml.mri.preprocessing.clinical_features.CLINICAL_FIELDS exactly.
MRI_REQUIRED_CLINICAL_FIELDS = [
    "sex", "age_at_visit", "education_years", "daddem", "momdem", "apoe",
    "MMSE", "ANIMALS", "tma", "tmb", "srtfree", "srttotal", "VEG",
    "digsym", "asscmem", "mentcont", "DEP",
]


def _clinical_snapshot_coverage(patient):
    """Merge every snapshot for a patient into one values dict, most recent wins."""
    merged = {}
    for snapshot in patient.clinical_feature_snapshots.order_by("recorded_date"):
        merged.update({k: v for k, v in snapshot.values.items() if v not in (None, "")})
    return merged


def _safe_demo_fixture_path(raw_path):
    """Resolve a stored demo_mri_fixture path only if it stays inside the
    repository's preprocessed research-data tree (defense against a crafted
    research_metadata payload pointing outside the sandboxed fixture root)."""
    if not raw_path:
        return None
    safe_roots = [(settings.REPO_ROOT / "data" / "data" / "preprocessed").resolve()]
    if getattr(settings, "MRI_FUSION_ENABLED", False):
        safe_roots.append(settings.MRI_FUSION_PROCESSED_DIR.resolve())
    try:
        candidate = Path(raw_path).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    if not any(candidate.is_relative_to(root) for root in safe_roots):
        return None
    return candidate


@login_required(login_url="login")
@doctor_required
@require_GET
def mri_scan_clinical_context(request):
    from .services.mri_clinical_csv import lookup_scan_clinical

    try:
        result = lookup_scan_clinical(request.GET.get("filename", ""))
    except (OSError, UnicodeError):
        return JsonResponse({"message": "Clinical CSV unavailable; enter values manually."}, status=503)
    except ValueError as exc:
        return JsonResponse({"message": str(exc)}, status=400)
    response = JsonResponse(result)
    response["Cache-Control"] = "no-store"
    return response


@login_required(login_url="login")
@doctor_required
@require_GET
def mri_patient_clinical_context(request, patient_id):
    """Live clinical-input coverage for the MRI form, fetched when a
    clinician selects a patient so stored values don't have to be retyped."""
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    values = _clinical_snapshot_coverage(patient)

    sex_value = values.get("sex")
    sex_choice = None
    if sex_value is not None:
        try:
            sex_choice = canonical_sex(sex_value)
        except ValueError:
            sex_choice = None
    if not sex_choice or sex_choice == Patient.Sex.UNKNOWN:
        sex_choice = patient.sex if patient.sex != Patient.Sex.UNKNOWN else None

    fields = {}
    for name in MRI_REQUIRED_CLINICAL_FIELDS:
        if name == "sex":
            continue
        raw = values.get(name)
        if raw in (None, ""):
            continue
        if name in {"daddem", "momdem"}:
            try:
                value = float(raw)
                if value in {0, 1, 5, 9}:
                    fields[name] = str(int(value))
            except (TypeError, ValueError):
                continue
        else:
            try:
                fields[name] = float(raw)
            except (TypeError, ValueError):
                continue
    if sex_choice:
        fields["sex"] = sex_choice

    available_count = len(fields)

    demo_fixture_name = None
    for snapshot in patient.clinical_feature_snapshots.order_by("-recorded_date"):
        raw_fixture = (snapshot.research_metadata or {}).get("demo_mri_fixture")
        resolved = _safe_demo_fixture_path(raw_fixture)
        if resolved:
            demo_fixture_name = resolved.name
            break

    return JsonResponse({
        "patient_id": patient.pk,
        "patient_name": patient.full_name,
        "source_dataset": patient.source_dataset,
        "is_demo": patient.is_demo,
        "fields": fields,
        "available_count": available_count,
        "total_fields": len(MRI_REQUIRED_CLINICAL_FIELDS),
        "demo_fixture_name": demo_fixture_name,
    })


@login_required(login_url="login")
@doctor_required
def screening_mri(request):
    """Canonical clinician-only MRI route; legacy route remains compatible."""
    return mri_analysis(request)


@login_required(login_url="login")
@doctor_required
@require_GET
def protected_media(request, path):
    root = settings.MEDIA_ROOT.resolve()
    candidate = (root / path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise Http404 from exc
    case = get_object_or_404(accessible_mri_cases(request.user), scan_file=path)
    if not candidate.is_file() or case.scan_file.name != path:
        raise Http404
    response = FileResponse(candidate.open("rb"), content_type="application/octet-stream")
    response["Content-Disposition"] = f'attachment; filename="{Path(path).name}"'
    response["Cache-Control"] = "private, no-store"
    return response


def memory_assistant(request):
    return render_page(
        request,
        "pages/memory_assistant.html",
        "memory_assistant",
        {
            "assistant_is_limited": not request.user.is_authenticated,
            "assistant_disclaimer": ASSISTANT_DISCLAIMER,
        },
    )


@login_required(login_url="login")
@require_POST
def save_game_result(request):
    game_type = request.POST.get("game_type", "").strip()
    challenge = request.POST.get("challenge", "").strip()
    user_response = request.POST.get("user_response", "").strip()

    try:
        score = int(request.POST.get("score", "0"))
    except (TypeError, ValueError):
        return error_response({"score": ["Score must be a whole number."]})

    is_successful = request.POST.get("is_successful", "").lower() in {"true", "1", "yes", "on"}
    valid_game_types = {choice for choice, _label in CognitiveGameResult.GameType.choices}

    errors = {}
    if game_type not in valid_game_types:
        errors["game_type"] = ["Choose a valid game type."]
    if not challenge:
        errors["challenge"] = ["Challenge is required."]
    if score < 0 or score > 100:
        errors["score"] = ["Score must be between 0 and 100."]
    if errors:
        return error_response(errors)

    result = CognitiveGameResult.objects.create(
        user=request.user,
        game_type=game_type,
        challenge=challenge,
        user_response=user_response,
        is_successful=is_successful,
        score=score,
    )

    return JsonResponse({"ok": True, "result": serialize_game_result(result)})


@login_required(login_url="login")
def appointments(request):
    today = timezone.localdate()
    upcoming_appointments = visible_appointments(request.user).filter(
        appointment_date__gte=today,
        status__in=ACTIVE_APPOINTMENT_STATUSES,
    ).order_by("appointment_date", "appointment_time", "time_window")[:8]
    current_step = 1
    step_one_form = AppointmentRequestStepOneForm()
    doctor_form = AppointmentDoctorChoiceForm(doctor_choices=[])
    booking_payload = {}
    available_doctors = []
    selected_doctor = ""

    if request.method == "POST":
        current_step = int(request.POST.get("booking_step", "1"))
        booking_payload = get_booking_payload(request.POST)
        step_one_form = AppointmentRequestStepOneForm(booking_payload)

        if current_step == 1:
            if step_one_form.is_valid():
                booking_payload["appointment_date"] = step_one_form.cleaned_data["appointment_date"].isoformat()
                available_doctors = get_available_doctors_for_slot(
                    step_one_form.cleaned_data["appointment_date"],
                    step_one_form.cleaned_data["time_window"],
                )
                if available_doctors:
                    doctor_form = AppointmentDoctorChoiceForm(
                        doctor_choices=[(doctor["name"], doctor["name"]) for doctor in available_doctors]
                    )
                    current_step = 2
                else:
                    step_one_form.add_error(
                        None,
                        "No doctors are available for that day and time period. Please choose another slot.",
                    )
        elif step_one_form.is_valid():
            booking_payload["appointment_date"] = step_one_form.cleaned_data["appointment_date"].isoformat()
            available_doctors = get_available_doctors_for_slot(
                step_one_form.cleaned_data["appointment_date"],
                step_one_form.cleaned_data["time_window"],
            )
            doctor_form = AppointmentDoctorChoiceForm(
                request.POST if current_step == 2 else None,
                doctor_choices=[(doctor["name"], doctor["name"]) for doctor in available_doctors],
            )

            if current_step == 2:
                if doctor_form.is_valid():
                    selected_doctor = doctor_form.cleaned_data["doctor_name"]
                    current_step = 3
                else:
                    current_step = 2
            elif current_step == 3:
                selected_doctor = request.POST.get("doctor_name", "").strip()
                valid_doctor_names = {doctor["name"] for doctor in available_doctors}
                if selected_doctor not in valid_doctor_names:
                    doctor_form = AppointmentDoctorChoiceForm(
                        doctor_choices=[(doctor["name"], doctor["name"]) for doctor in available_doctors]
                    )
                    doctor_form.add_error("doctor_name", "Please choose an available doctor.")
                    current_step = 2
                else:
                    try:
                        with transaction.atomic():
                            appointment = Appointment.objects.create(
                                user=request.user,
                                patient=Patient.objects.filter(user=request.user).first(),
                                doctor=get_doctor_user_by_name(selected_doctor),
                                patient_name=step_one_form.cleaned_data["patient_name"],
                                email=step_one_form.cleaned_data["email"],
                                doctor_name=selected_doctor,
                                appointment_date=step_one_form.cleaned_data["appointment_date"],
                                appointment_time=APPOINTMENT_TIME_DEFAULTS[step_one_form.cleaned_data["time_window"]],
                                time_window=step_one_form.cleaned_data["time_window"],
                                notes=step_one_form.cleaned_data["notes"],
                            )
                    except IntegrityError:
                        doctor_form.add_error(
                            "doctor_name",
                            "That slot was just booked. Please choose another doctor or time.",
                        )
                        current_step = 2
                    else:
                        sync_appointment_reminder(appointment, user=request.user)
                        profile = get_care_profile(request.user)
                        if profile.patient_name == "Patient":
                            profile.patient_name = appointment.patient_name
                            profile.save(update_fields=["patient_name", "updated_at"])
                        messages.success(request, "Appointment booked successfully.")
                        return redirect("appointments")

    return render_page(
        request,
        "pages/appointments.html",
        "appointments",
        {
            "appointment_step": current_step,
            "appointment_form": step_one_form,
            "doctor_form": doctor_form,
            "booking_payload": booking_payload,
            "available_doctors": available_doctors,
            "selected_doctor": selected_doctor,
            "upcoming_appointments": upcoming_appointments,
        },
    )


@login_required(login_url="login")
def wellness(request):
    form = WellnessEntryForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        entry = form.save(commit=False)
        entry.user = request.user
        entry.save()
        messages.success(request, "Wellness check-in saved.")
        return redirect("wellness")

    entries = WellnessEntry.objects.filter(user=request.user)
    latest_entry = entries.first()
    history = list(entries[:14])
    average_score = (
        round(sum(e.wellness_score for e in history) / len(history)) if history else None
    )

    # Oldest-first, with a bar height, so the template can draw the trend
    # without doing arithmetic in the markup.
    trend = [
        {
            "date": e.entry_date,
            "score": e.wellness_score,
            "height": max(e.wellness_score, 3),
            "mood": e.get_mood_display(),
        }
        for e in reversed(history)
    ]

    averages = entries.aggregate(
        sleep=Avg("sleep_hours"),
        hydration=Avg("hydration_glasses"),
        walk=Avg("walk_minutes"),
    )

    return render_page(
        request,
        "pages/wellness.html",
        "wellness",
        {
            "wellness_form": form,
            "latest_entry": latest_entry,
            "history": history[:7],
            "average_score": average_score,
            "trend": trend,
            "avg_sleep": round(averages["sleep"], 1) if averages["sleep"] else None,
            "avg_hydration": round(averages["hydration"], 1) if averages["hydration"] else None,
            "avg_walk": round(averages["walk"]) if averages["walk"] else None,
            "entry_count": entries.count(),
        },
    )


# The playable games. ``id`` is the URL/UI slug; ``game_type`` is the value
# stored on CognitiveGameResult. They differ for the sequence game
# ("sequence" vs "number_sequence"), so the mapping is spelled out here rather
# than assumed - aggregating on the wrong one silently returns zero rows.
GAME_CATALOGUE = [
    {
        "id": "matching",
        "game_type": CognitiveGameResult.GameType.MATCHING,
        "name": "Matching Game",
        "icon": "fa-clone",
        "description": "Find eight matching pairs with clear visual symbols and round progress.",
    },
    {
        "id": "sequence",
        "game_type": CognitiveGameResult.GameType.NUMBER_SEQUENCE,
        "name": "Number Sequence",
        "icon": "fa-list-ol",
        "description": "Remember a number sequence, then enter it after the countdown.",
    },
    {
        "id": "word_recall",
        "game_type": CognitiveGameResult.GameType.WORD_RECALL,
        "name": "Word Recall",
        "icon": "fa-spell-check",
        "description": "Memorize a short word list, then recall each unique word once.",
    },
]


def game_stats_for(user):
    """Per-game totals for the signed-in user, in catalogue order."""
    rows = (
        CognitiveGameResult.objects.filter(user=user)
        .values("game_type")
        .annotate(
            plays=Count("id"),
            best=Max("score"),
            average=Avg("score"),
            wins=Count("id", filter=Q(is_successful=True)),
            last_played=Max("created_at"),
        )
    )
    by_type = {row["game_type"]: row for row in rows}

    catalogue = []
    for game in GAME_CATALOGUE:
        stats = by_type.get(game["game_type"])
        catalogue.append({
            **game,
            "plays": stats["plays"] if stats else 0,
            "best": stats["best"] if stats else None,
            "average": round(stats["average"]) if stats and stats["average"] is not None else None,
            "wins": stats["wins"] if stats else 0,
            "last_played": stats["last_played"] if stats else None,
        })
    return catalogue


@login_required(login_url="login")
def games(request):
    catalogue = game_stats_for(request.user)
    results = CognitiveGameResult.objects.filter(user=request.user)

    return render_page(
        request,
        "pages/games.html",
        "games",
        {
            "games_list": catalogue,
            "recent_results": results[:10],
            "total_plays": sum(game["plays"] for game in catalogue),
            "overall_best": max((g["best"] for g in catalogue if g["best"] is not None), default=None),
        },
    )


@login_required(login_url="login")
def game_play(request):
    game_type = request.GET.get("game", "matching")
    game = next((item for item in GAME_CATALOGUE if item["id"] == game_type), None)
    if game is None:
        raise Http404("Unknown cognitive game.")
    return render_page(
        request,
        "pages/game_play.html",
        "games",
        {
            "game_type": game_type,
            "game": game,
        },
    )


@login_required(login_url="login")
@doctor_required
@voice_feature_enabled
def xgboost_screening(request):
    form = QuestionnaireScreeningForm(
        request.POST or None,
        request.FILES or None,
        user=request.user,
    )
    voice_result = None

    if request.method == "POST" and form.is_valid():
        voice_file = form.cleaned_data.get("voice_sample")
        if voice_file:
            raw_voice = voice_file.read()
            voice_metadata = {
                "age": form.cleaned_data.get("age"),
                "sex": form.cleaned_data.get("gender"),
                "mmse": form.cleaned_data.get("mmse"),
                "transcript": form.cleaned_data.get("transcript", ""),
            }

            try:
                voice_result = predict_voice(raw_voice, voice_metadata)
                VoiceScreening.record(
                    voice_result,
                    user=request.user,
                    patient=form.cleaned_data.get("patient"),
                    source=VoiceScreening.Source.QUESTIONNAIRE,
                    metadata=voice_metadata,
                )
                messages.success(request, "Voice screening completed.")
            except Exception as exc:
                err_msg = str(exc)
                if "Voice screening quality gate failed" in err_msg:
                    clean_msg = err_msg.replace("Voice screening quality gate failed: ", "")
                    form.add_error("voice_sample", f"Voice screening quality gate failed: {clean_msg}")
                else:
                    reference = record_processing_error(
                        logger, request, "voice_screening_failed", exc
                    )
                    form.add_error(
                        None,
                        f"Screening could not be completed. Reference: {reference}",
                    )
        else:
            form.add_error("voice_sample", "Voice sample is required for this screening.")

    # We mock questionnaire_sections to just contain voice form fields
    questionnaire_sections = [
        {
            "title": "Voice Screening",
            "description": "Voice-based cognitive decision support for clinician review.",
            "bound_fields": [form[field_name] for field_name in ["patient", "age", "gender", "mmse", "voice_sample", "transcript"] if field_name in form.fields],
        }
    ]

    return render_page(
        request,
        "pages/screening_questionnaire.html",
        "xgboost_screening",
        {
            "questionnaire_form": form,
            "questionnaire_sections": questionnaire_sections,
            "lifestyle_result": None,
            "voice_result": voice_result,
        },
    )


@login_required(login_url="login")
@doctor_required
def screening_overview(request):
    """Clinician-first entry point for all assessment modalities."""
    patient_queryset = doctor_patients(request.user)
    mri_cases = accessible_mri_cases(request.user).select_related("patient")[:8]
    voice_cases = VoiceScreening.objects.filter(
        Q(patient__in=patient_queryset) | Q(user=request.user)
    ).select_related("patient")[:8]
    return render_page(
        request,
        "pages/screening_overview.html",
        "screening_overview",
        {"mri_cases": mri_cases, "voice_cases": voice_cases},
    )


@login_required(login_url="login")
@doctor_required
def screening_processing(request):
    jobs = InferenceJob.objects.filter(
        Q(mri_case__patient__doctor=request.user) | Q(mri_case__user=request.user)
    ).select_related("mri_case", "mri_case__patient")[:50]
    return render_page(request, "pages/screening_processing.html", "screening_processing", {"jobs": jobs})


@login_required(login_url="login")
@doctor_required
def screening_review_queue(request):
    mri_cases = accessible_mri_cases(request.user).filter(
        status__in=[MRICase.Status.COMPLETE, MRICase.Status.FLAGGED]
    ).select_related("patient", "model_run", "model_run__patient_reviewed_by")[:50]
    voice_screenings = VoiceScreening.objects.filter(
        Q(patient__doctor=request.user) | Q(user=request.user)
    ).select_related("patient", "model_run", "model_run__patient_reviewed_by")[:50]
    evaluation_cases = EvaluationCase.objects.filter(
        primary_clinician=request.user,
        patient__doctor=request.user,
    ).select_related("patient").prefetch_related(
        "cognitive_assessments", "functional_assessments", "mri_cases", "voice_screenings",
    )[:50]
    review_items = []
    for evaluation in evaluation_cases:
        board = build_evidence_board(evaluation)
        if board["flags"] or evaluation.status in {
            EvaluationCase.Status.REVIEW,
            EvaluationCase.Status.REVIEWED,
        }:
            review_items.append({
                "case": evaluation,
                "board": board,
                "reason": board["flags"][0]["title"] if board["flags"] else "Ready for clinical review",
            })
    reports = Report.objects.filter(
        clinician=request.user,
        patient__doctor=request.user,
        status__in=[Report.Status.READY, Report.Status.DRAFT],
    ).select_related("patient", "evaluation_case")[:50]
    return render_page(
        request,
        "pages/screening_review_queue.html",
        "screening_review_queue",
        {
            "mri_cases": mri_cases,
            "voice_screenings": voice_screenings,
            "review_items": review_items,
            "review_reports": reports,
        },
    )

@login_required(login_url="login")
@require_POST
@voice_feature_enabled
def validate_voice_sample(request):
    voice_file = request.FILES.get("voice_sample")
    if not voice_file:
        return JsonResponse({"ok": False, "errors": "Voice sample is required."})

    try:
        validate_voice_upload(voice_file)
        raw_voice = voice_file.read()
        
        # Get metadata fields
        age = request.POST.get("age")
        gender = request.POST.get("gender")
        mmse = request.POST.get("mmse")

        # Import ML functions
        from ml.voice.pipeline import (
            _validate_voice_gate,
            coerce_optional_number,
            extract_audio_feature_values,
            preprocess_audio,
        )

        sample_rate, processed_audio = preprocess_audio(raw_voice)
        audio_features, diagnostics = extract_audio_feature_values(sample_rate, processed_audio)

        # Build combined features to format them for _validate_voice_gate
        combined_features = {}
        for key, val in [("age", age), ("sex", gender), ("mmse", mmse)]:
            if val not in (None, ""):
                combined_features[key] = coerce_optional_number(val)
            else:
                combined_features[key] = None

        # Pass a dummy transcript to bypass transcript length checks during intermediate audio validation
        dummy_transcript = "word " * 30
        
        _validate_voice_gate(
            diagnostics=diagnostics,
            metadata_features={
                "age": combined_features.get("age"),
                "sex": combined_features.get("sex"),
                "mmse": combined_features.get("mmse"),
            },
            transcript_word_count=30,
            transcript_text=dummy_transcript,
        )
        return JsonResponse({"ok": True})
    except Exception as exc:
        err_msg = str(exc)
        if "Voice screening quality gate failed" in err_msg:
            clean_msg = err_msg.replace("Voice screening quality gate failed: ", "")
            return JsonResponse({"ok": False, "errors": clean_msg})
        reference = record_processing_error(logger, request, "voice_validation_failed", exc)
        return JsonResponse(
            {"ok": False, "errors": f"Validation failed. Reference: {reference}"},
            status=400,
    )


VOICE_DRAFT_SESSION_KEY = "voice_screening_draft"
VOICE_DRAFT_DIR = "voice_drafts"
VOICE_DRAFT_MAX_AGE = timedelta(hours=1)


def _voice_draft_root():
    root = (settings.MEDIA_ROOT / VOICE_DRAFT_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _discard_voice_draft(request):
    draft = request.session.pop(VOICE_DRAFT_SESSION_KEY, None)
    request.session.modified = True
    if not draft:
        return
    token = str(draft.get("token", ""))
    path = _voice_draft_root() / f"{token}.wav"
    if path.parent == _voice_draft_root() and path.exists():
        path.unlink()


def _store_voice_draft(request, upload):
    _discard_voice_draft(request)
    token = uuid.uuid4().hex
    path = _voice_draft_root() / f"{token}.wav"
    with path.open("wb") as target:
        for chunk in upload.chunks():
            target.write(chunk)
    upload.seek(0)
    request.session[VOICE_DRAFT_SESSION_KEY] = {
        "token": token,
        "name": Path(upload.name).name,
        "created_at": timezone.now().timestamp(),
        "form_data": {
            key: request.POST.get(key, "")
            for key in ("patient", "age", "gender", "mmse", "transcript")
        },
    }
    request.session.modified = True
    return path


def _load_voice_draft(request):
    draft = request.session.get(VOICE_DRAFT_SESSION_KEY)
    if not draft:
        return None
    if timezone.now().timestamp() - float(draft.get("created_at", 0)) > VOICE_DRAFT_MAX_AGE.total_seconds():
        _discard_voice_draft(request)
        return None
    token = str(draft.get("token", ""))
    if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
        _discard_voice_draft(request)
        return None
    path = _voice_draft_root() / f"{token}.wav"
    if not path.is_file():
        _discard_voice_draft(request)
        return None
    return SimpleUploadedFile(
        draft.get("name") or "voice-recording.wav",
        path.read_bytes(),
        content_type="audio/wav",
    )


def _safe_adress_path(raw_path):
    """Resolve a stored ADReSS wav/transcript path only if it stays inside
    the extracted research-data tree (same sandboxing approach as the MRI
    demo fixtures)."""
    if not raw_path:
        return None
    safe_root = (settings.REPO_ROOT / "ADReSS-IS2020-data" / "ADReSS-IS2020-data").resolve()
    try:
        candidate = Path(raw_path).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    try:
        candidate.relative_to(safe_root)
    except ValueError:
        return None
    return candidate


@login_required(login_url="login")
@doctor_required
@require_GET
@voice_feature_enabled
def voice_patient_clinical_context(request, patient_id):
    """Live clinical-input coverage for the Voice form, plus whether this
    patient has a paired ADReSS demo recording that can be preloaded."""
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    values = _clinical_snapshot_coverage(patient)

    age = values.get("age_at_visit")
    mmse = values.get("MMSE")
    gender = None
    sex_value = values.get("sex") or (patient.sex if patient.sex != Patient.Sex.UNKNOWN else None)
    if sex_value:
        try:
            encoded = encode_sex_for_voice(sex_value)
            gender = int(encoded) if encoded is not None else None
        except ValueError:
            gender = None

    available_count = sum(1 for value in (age, gender, mmse) if value is not None)

    demo_wav = demo_transcript_text = demo_group = None
    for snapshot in patient.clinical_feature_snapshots.order_by("-recorded_date"):
        meta = snapshot.research_metadata or {}
        wav_path = _safe_adress_path(meta.get("demo_voice_wav"))
        if wav_path:
            demo_wav = wav_path.name
            demo_transcript_text = meta.get("demo_voice_transcript_text") or ""
            demo_group = meta.get("demo_voice_group") or ""
            break

    return JsonResponse({
        "patient_id": patient.pk,
        "patient_name": patient.full_name,
        "source_dataset": patient.source_dataset,
        "is_demo": patient.is_demo,
        "age": age,
        "gender": gender,
        "mmse": mmse,
        "available_count": available_count,
        "total_fields": 3,
        "demo_recording_available": bool(demo_wav),
        "demo_recording_name": demo_wav,
        "demo_transcript_text": demo_transcript_text,
        "demo_group": demo_group,
    })


@login_required(login_url="login")
@doctor_required
@voice_feature_enabled
def voice_test(request):
    files = request.FILES.copy()
    data = request.POST.copy() if request.method == "POST" else request.POST
    uploaded = files.get("voice_sample")
    if request.method == "POST" and not uploaded and request.POST.get("demo_voice_sample"):
        import json
        manifest = settings.REPO_ROOT / "docs" / "voice-demo-manifest.json"
        subject = request.POST.get("demo_voice_sample")
        try:
            item = next(item for item in json.loads(manifest.read_text(encoding="utf-8")) if item["subject"] == subject)
            audio_path = settings.REPO_ROOT / item["wav"]
            files["voice_sample"] = SimpleUploadedFile(audio_path.name, audio_path.read_bytes(), content_type="audio/wav")
            if not data.get("transcript"):
                data["transcript"] = item.get("transcript", "")
        except (OSError, ValueError, StopIteration, KeyError):
            pass
    elif request.method == "POST" and not uploaded and data.get("patient_demo_voice") and data.get("patient"):
        # The clinician kept the recording that was automatically matched to
        # this imported ADReSS demo patient -- re-resolve it server-side from
        # the patient's own snapshot, never from a client-sent path.
        patient_for_demo = doctor_patients(request.user).filter(pk=data.get("patient")).first()
        if patient_for_demo:
            for snapshot in patient_for_demo.clinical_feature_snapshots.order_by("-recorded_date"):
                meta = snapshot.research_metadata or {}
                wav_path = _safe_adress_path(meta.get("demo_voice_wav"))
                if wav_path:
                    files["voice_sample"] = SimpleUploadedFile(wav_path.name, wav_path.read_bytes(), content_type="audio/wav")
                    if not data.get("transcript"):
                        data["transcript"] = meta.get("demo_voice_transcript_text", "")
                    break
    draft = request.session.get(VOICE_DRAFT_SESSION_KEY) or {}
    if request.method == "POST" and uploaded:
        _store_voice_draft(request, uploaded)
    elif request.method == "POST" and not uploaded:
        restored = _load_voice_draft(request)
        if restored:
            files["voice_sample"] = restored

    initial = draft.get("form_data", {}) if request.method == "GET" else None
    form = VoiceOnlyTestForm(
        data or None,
        files or None,
        user=request.user,
        initial=initial,
    )
    voice_result = None

    if request.method == "POST" and form.is_valid() and form.cleaned_data.get("cohort_case"):
        # Evaluation-cohort mode. `features.py` cannot reproduce the scale of the
        # published feature set (the study's extractor was never released), so
        # scoring live audio pins every sample to the probability floor. Here we
        # score the subject's stored feature row instead -- the same input the
        # model was validated on -- against a model held out from that row.
        case_id = form.cleaned_data["cohort_case"]
        try:
            voice_result = predict_cohort_case(case_id)
            patient = form.cleaned_data.get("patient")
            evaluation_case = (
                active_evaluation_case(patient, request.user)
                if patient and is_approved_doctor(request.user)
                else None
            )
            model_run = ModelRun.objects.create(
                evaluation_case=evaluation_case,
                patient=patient,
                clinical_snapshot=(
                    ClinicalFeatureSnapshot.objects.filter(patient=patient).first() if patient else None
                ),
                source_dataset="ADReSS-IS2020",
                external_subject_id=str(case_id),
                input_filename=f"evaluation-case-{case_id}",
                modality=ModelRun.Modality.VOICE,
                model_name="NeuroFuse voice assessment (evaluation cohort)",
                model_version=str(voice_result.get("model_source"))[:80],
                pipeline_version="cohort-row",
                input_snapshot={
                    "mode": "cohort",
                    "case_id": str(case_id),
                    "age": voice_result.get("age"),
                    "sex": voice_result.get("sex"),
                    "mmse": voice_result.get("mmse"),
                },
                status=ModelRun.Status.COMPLETE,
                output_payload=voice_result,
                created_by=request.user,
                started_at=timezone.now(),
                finished_at=timezone.now(),
            )
            VoiceScreening.record(
                voice_result,
                user=request.user,
                patient=patient,
                evaluation_case=evaluation_case,
                model_run=model_run,
                source=VoiceScreening.Source.VOICE_TEST,
                metadata={
                    "age": voice_result.get("age"),
                    "sex": voice_result.get("sex"),
                    "mmse": voice_result.get("mmse"),
                },
            )
            messages.success(request, f"Scored evaluation case {case_id}.")
        except KeyError:
            form.add_error("cohort_case", "That evaluation case is not in the test split.")
        except CohortUnavailable as exc:
            form.add_error("cohort_case", str(exc))
        except Exception as exc:
            reference = record_processing_error(logger, request, "voice_cohort_failed", exc)
            form.add_error(None, f"Evaluation case scoring failed. Reference: {reference}")

    elif request.method == "POST" and form.is_valid() and not getattr(
        settings, "VOICE_LIVE_CAPTURE_ENABLED", False
    ):
        form.add_error(
            None,
            "Live voice capture is disabled. Feature extraction from raw audio cannot "
            "reproduce the scale of the published training features, so the resulting "
            "score is not usable. Select an evaluation case instead.",
        )

    elif request.method == "POST" and form.is_valid():
        voice_file = form.cleaned_data["voice_sample"]
        raw_voice = voice_file.read()
        voice_metadata = {
            "age": form.cleaned_data.get("age"),
            "sex": form.cleaned_data.get("gender"),
            "mmse": form.cleaned_data.get("mmse"),
            "transcript": form.cleaned_data.get("transcript", ""),
        }
        try:
            voice_result = predict_voice(raw_voice, voice_metadata)
            patient = form.cleaned_data.get("patient")
            evaluation_case = (
                active_evaluation_case(patient, request.user)
                if patient and is_approved_doctor(request.user)
                else None
            )
            model_run = ModelRun.objects.create(
                evaluation_case=evaluation_case,
                patient=patient,
                clinical_snapshot=(ClinicalFeatureSnapshot.objects.filter(patient=patient).first() if patient else None),
                source_dataset=(patient.source_dataset if patient else ""),
                external_subject_id=(patient.external_subject_id if patient else ""),
                input_filename=Path(getattr(voice_file, "name", "voice-sample")).name,
                modality=ModelRun.Modality.VOICE,
                model_name="NeuroFuse voice assessment",
                model_version=str(voice_result.get("model_source") or "configured-runtime")[:80],
                pipeline_version="django-request",
                input_snapshot={
                    "age": voice_metadata.get("age"),
                    "sex": voice_metadata.get("sex"),
                    "mmse": voice_metadata.get("mmse"),
                    "transcript": voice_metadata.get("transcript", ""),
                    "filename": Path(getattr(voice_file, "name", "voice-sample")).name,
                    "source_dataset": patient.source_dataset if patient else "",
                    "external_subject_id": patient.external_subject_id if patient else "",
                },
                status=ModelRun.Status.COMPLETE,
                quality_control=voice_result.get("reliability") or {},
                output_payload=voice_result,
                created_by=request.user,
                started_at=timezone.now(),
                finished_at=timezone.now(),
            )
            VoiceScreening.record(
                voice_result,
                user=request.user,
                patient=patient,
                evaluation_case=evaluation_case,
                model_run=model_run,
                source=VoiceScreening.Source.VOICE_TEST,
                metadata=voice_metadata,
            )
            if patient:
                snapshot_values = {
                    "age_at_visit": voice_metadata["age"],
                    "sex": "male" if voice_metadata["sex"] == 0 else "female" if voice_metadata["sex"] == 1 else None,
                    "MMSE": voice_metadata["mmse"],
                }
                ClinicalFeatureSnapshot.objects.update_or_create(
                    patient=patient, source="clinician", source_dataset="", external_subject_id="",
                    defaults={"evaluation_case": evaluation_case, "recorded_date": timezone.localdate(), "created_by": request.user, "values": {k: v for k, v in snapshot_values.items() if v is not None}},
                )
                model_run.clinical_snapshot = ClinicalFeatureSnapshot.objects.filter(patient=patient).first()
                model_run.save(update_fields=["clinical_snapshot"])
            _discard_voice_draft(request)
            messages.success(request, "Voice model test completed.")
        except Exception as exc:
            reference = record_processing_error(logger, request, "voice_test_failed", exc)
            form.add_error(None, f"Voice test failed. Reference: {reference}")

    return render_page(
        request,
        "pages/voice_test.html",
        "voice_test",
        {
            "voice_test_form": form,
            "voice_result": voice_result,
            "voice_live_capture_enabled": getattr(settings, "VOICE_LIVE_CAPTURE_ENABLED", False),
            "screening_history": (
                VoiceScreening.objects.filter(user=request.user)[:10]
                if request.user.is_authenticated
                else []
            ),
            "voice_draft_available": bool(request.session.get(VOICE_DRAFT_SESSION_KEY)),
            "voice_draft_name": (request.session.get(VOICE_DRAFT_SESSION_KEY) or {}).get("name", ""),
        },
    )


@login_required(login_url="login")
@doctor_required
@voice_feature_enabled
def screening_voice(request):
    """Canonical clinician voice route; remote assignment can use legacy flow."""
    return voice_test(request)


@require_GET
def memory_assistant_state(request):
    return assistant_state_response(request)


@require_POST
def memory_assistant_message(request):
    message = request.POST.get("message", "").strip()
    if not message:
        return error_response({"message": ["Please enter a message."]})

    if request.user.is_authenticated:
        handle_chat_message(message, request.session, request.user)
    else:
        append_public_message(request.session, "user", "general", message)
        response, category = get_public_chat_response(message)
        append_public_message(request.session, "bot", category, response)

    return assistant_state_response(request)


@require_POST
def memory_assistant_action(request):
    action = request.POST.get("action", "").strip()

    if request.user.is_authenticated:
        if action not in ACTION_LABELS:
            return error_response({"action": ["Unknown assistant action."]})
        ChatMessage.objects.create(
            user=request.user,
            role=ChatMessage.Role.USER,
            category=ChatMessage.Category.GENERAL,
            message=ACTION_LABELS[action],
        )
        response, category = handle_quick_action(action, request.session, request.user)
        log_bot_message(request.user, response, category)
        return assistant_state_response(request)

    action_map = {item["id"]: item["label"] for item in PUBLIC_ASSISTANT_ACTIONS}
    if action not in action_map:
        return error_response({"action": ["Unknown assistant action."]})
    append_public_message(request.session, "user", "general", action_map[action])
    append_public_message(request.session, "bot", "faq", PUBLIC_ACTION_RESPONSES[action])
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_profile_save(request):
    profile = get_care_profile(request.user)
    form = CareProfileForm(request.POST, instance=profile)
    if not form.is_valid():
        return form_error_response(form)
    form.save()
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_reminder_create(request):
    form = ReminderForm(request.POST)
    if not form.is_valid():
        return form_error_response(form)
    reminder = form.save(commit=False)
    reminder.user = request.user
    reminder.save()
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_reminder_toggle(request, reminder_id):
    reminder = get_object_or_404(Reminder, pk=reminder_id, user=request.user)
    reminder.is_completed = not reminder.is_completed
    reminder.save(update_fields=["is_completed"])
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_appointment_create(request):
    form = AppointmentForm(request.POST)
    if not form.is_valid():
        return form_error_response(form)
    appointment = form.save(commit=False)
    appointment.user = request.user
    appointment.doctor = get_doctor_user_by_name(appointment.doctor_name)
    appointment.save()
    sync_appointment_reminder(appointment, user=request.user)
    profile = get_care_profile(request.user)
    if profile.patient_name == "Patient":
        profile.patient_name = appointment.patient_name
        profile.save(update_fields=["patient_name", "updated_at"])
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_doctor_visit_create(request):
    form = DoctorVisitForm(request.POST)
    if not form.is_valid():
        return form_error_response(form)
    visit = form.save(commit=False)
    visit.user = request.user
    visit.save()
    profile = get_care_profile(request.user)
    profile.doctor_name = visit.doctor_name
    profile.doctor_advice = visit.advice
    if visit.next_checkup:
        profile.next_checkup = visit.next_checkup
    profile.save(update_fields=["doctor_name", "doctor_advice", "next_checkup", "updated_at"])
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_health_note_create(request):
    form = HealthNoteForm(request.POST)
    if not form.is_valid():
        return form_error_response(form)
    note = form.save(commit=False)
    note.user = request.user
    note.save()
    return assistant_state_response(request)


@require_POST
@assistant_login_required
def memory_assistant_alert_resolve(request, alert_id):
    alert = get_object_or_404(CareAlert, pk=alert_id, user=request.user)
    alert.is_active = False
    alert.save(update_fields=["is_active"])
    return assistant_state_response(request)


# --- Clinical: patient records -------------------------------------------
#
# Every view here is doctor-only AND scoped to the signed-in clinician's own
# patients. The scoping is the part that matters: without it any doctor could
# read another doctor's roster by guessing an id.

def visible_appointments(user):
    """Appointments this user may see.

    A clinician sees the ones booked with them; everyone else sees the ones
    they booked. Without this every signed-in account could read every other
    patient's name, email, and schedule.
    """
    if is_doctor(user):
        return Appointment.objects.filter(Q(doctor=user) | Q(user=user))
    return Appointment.objects.filter(user=user)


def doctor_patients(user):
    """The patient records this clinician may see."""
    return Patient.objects.filter(doctor=user)


@login_required(login_url="login")
@doctor_required
def patient_list(request):
    query = (request.GET.get("q") or "").strip()
    stage = (request.GET.get("stage") or "").strip()
    source = (request.GET.get("source") or "").strip()

    base = doctor_patients(request.user)
    source_choices = [
        (value, value)
        for value in base.exclude(source_dataset="").values_list("source_dataset", flat=True).distinct().order_by("source_dataset")
    ]

    patients = base
    if query:
        patients = patients.filter(full_name__icontains=query)
    if stage in dict(Patient.Stage.choices):
        patients = patients.filter(stage=stage)
    if source == "manual":
        patients = patients.filter(is_demo=False)
    elif source:
        patients = patients.filter(source_dataset=source)

    paginator = Paginator(patients, 25)
    page_number = request.GET.get("page") or 1
    page = paginator.get_page(page_number)

    return render_page(
        request,
        "pages/patient_list.html",
        "patients",
        {
            "patients": page,
            "page_obj": page,
            "query": query,
            "active_stage": stage,
            "active_source": source,
            "stage_choices": Patient.Stage.choices,
            "source_choices": source_choices,
            "total_count": base.count(),
            "filtered_count": patients.count(),
        },
    )


@login_required(login_url="login")
@doctor_required
def patient_create(request):
    if request.method == "POST":
        form = PatientRecordForm(request.POST)
        if form.is_valid():
            patient = form.save(commit=False)
            patient.doctor = request.user
            patient.save()
            messages.success(request, f"Added {patient.full_name} to your patients.")
            return redirect("patient_detail", patient_id=patient.pk)
        messages.error(request, "Please correct the errors below.")
    else:
        form = PatientRecordForm()

    return render_page(
        request,
        "pages/patient_form.html",
        "patients",
        {"form": form, "is_edit": False},
    )


CLINICAL_SNAPSHOT_LABELS = [
    ("age_at_visit", "Age at visit"),
    ("education_years", "Education (years)"),
    ("MMSE", "MMSE score"),
    ("apoe", "APOE genotype"),
    ("daddem", "Father had dementia"),
    ("momdem", "Mother had dementia"),
    ("ANIMALS", "Animal fluency"),
    ("tma", "Trail Making Test A"),
    ("tmb", "Trail Making Test B"),
    ("srtfree", "Selective Reminding (free recall)"),
    ("srttotal", "Selective Reminding (total)"),
    ("VEG", "Verbal fluency (vegetables)"),
    ("digsym", "Digit Symbol score"),
    ("asscmem", "Associate memory score"),
    ("mentcont", "Mental control score"),
    ("DEP", "Depression score"),
]
CLINICAL_SNAPSHOT_YES_NO = {"daddem", "momdem"}


def _clinical_snapshot_display(patient):
    """Populated clinical values for the patient-record overview -- missing
    values are simply omitted rather than padded out with "Not recorded"."""
    values = _clinical_snapshot_coverage(patient)
    rows = []
    for key, label in CLINICAL_SNAPSHOT_LABELS:
        raw = values.get(key)
        if raw in (None, ""):
            continue
        if key in CLINICAL_SNAPSHOT_YES_NO:
            try:
                display = "Yes" if float(raw) else "No"
            except (TypeError, ValueError):
                continue
        else:
            try:
                number = float(raw)
                display = f"{number:g}"
            except (TypeError, ValueError):
                display = str(raw)
        rows.append({"label": label, "value": display})
    latest_snapshot = patient.clinical_feature_snapshots.order_by("-recorded_date").first()
    return {
        "rows": rows,
        "available_count": len(rows),
        "total_fields": len(CLINICAL_SNAPSHOT_LABELS),
        "latest_snapshot": latest_snapshot,
    }


@login_required(login_url="login")
@doctor_required
def patient_detail(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    appointments = Appointment.objects.filter(patient=patient)[:10]
    evaluation_cases = patient.evaluation_cases.select_related("primary_clinician")[:10]
    mri_cases = patient.mri_cases.select_related("model_run")[:10]
    reports = patient.reports.select_related("evaluation_case", "clinician")[:10]
    # A patient only has screening results if their record is linked to a real
    # account - the screening views run against the signed-in user.
    screenings = VoiceScreening.objects.filter(
        Q(patient=patient) | Q(patient__isnull=True, user=patient.user)
    )[:10] if patient.user_id else VoiceScreening.objects.filter(patient=patient)[:10]
    activity_account = patient.user
    game_results = (
        CognitiveGameResult.objects.filter(user=activity_account)[:10] if activity_account else []
    )
    memory_results = (
        MemoryTestResult.objects.filter(user=activity_account)[:10] if activity_account else []
    )
    timeline_filter = request.GET.get("timeline", "all")
    timeline = patient_timeline(patient)
    if timeline_filter != "all":
        timeline = [event for event in timeline if event["kind"] == timeline_filter]
    latest_case = evaluation_cases[0] if evaluation_cases else None
    full_timeline = request.resolver_match.url_name == "patient_timeline"
    clinical_snapshot = _clinical_snapshot_display(patient)

    return render_page(
        request,
        "pages/patient_detail.html",
        "patients",
        {
            "patient": patient,
            "clinical_snapshot": clinical_snapshot,
            "appointments": appointments,
            "screenings": screenings,
            "game_results": game_results,
            "memory_results": memory_results,
            "evaluation_cases": evaluation_cases,
            "mri_cases": mri_cases,
            "reports": reports,
            "timeline": timeline,
            "timeline_filter": timeline_filter,
            "full_timeline": full_timeline,
            "timeline_display": timeline if full_timeline else timeline[:8],
            "latest_case": latest_case,
            "timeline_filters": [
                ("all", "All"), ("evaluation", "Evaluations"),
                ("cognitive", "Cognitive"), ("mri", "MRI"),
                ("voice", "Voice"), ("report", "Reports"),
                ("appointment", "Appointments"),
            ],
        },
    )


@login_required(login_url="login")
@doctor_required
def cognitive_assessment_create(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    case = active_evaluation_case(patient, request.user)
    form = CognitiveAssessmentForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        assessment = form.save(commit=False)
        assessment.patient = patient
        assessment.evaluation_case = case
        assessment.administered_by = request.user
        assessment.save()
        messages.success(request, "Cognitive assessment recorded in the evaluation case.")
        return redirect("patient_detail", patient_id=patient.pk)
    return render_page(request, "pages/cognitive_assessment_form.html", "patients", {
        "form": form, "patient": patient, "evaluation_case": case,
    })


def _clinician_case(request, case_id):
    return get_object_or_404(
        EvaluationCase.objects.select_related("patient", "primary_clinician").filter(
            primary_clinician=request.user,
            patient__doctor=request.user,
        ),
        pk=case_id,
    )


@login_required(login_url="login")
@doctor_required
def evaluation_review(request, case_id):
    case = _clinician_case(request, case_id)
    review, _ = ClinicalReview.objects.get_or_create(
        evaluation_case=case,
        defaults={"reviewer": request.user},
    )
    form = ClinicalReviewForm(request.POST or None, instance=review)
    if request.method == "POST" and form.is_valid():
        review = form.save(commit=False)
        review.reviewer = request.user
        action = request.POST.get("action", "save")
        if action == "mark_reviewed":
            review.status = ClinicalReview.Status.FINAL
            review.reviewed_at = timezone.now()
            case.status = EvaluationCase.Status.REVIEWED
            case.save(update_fields=["status", "updated_at"])
        else:
            review.status = ClinicalReview.Status.DRAFT
        review.save()
        messages.success(request, "Clinical review saved." if action == "save" else "Evaluation marked reviewed.")
        return redirect("evaluation_review", case_id=case.pk)
    board = build_evidence_board(case)
    return render_page(request, "pages/evaluation_review.html", "screening_review_queue", {
        "case": case,
        "board": board,
        "review": review,
        "review_form": form,
    })


@login_required(login_url="login")
@doctor_required
def report_detail(request, report_id):
    report = get_object_or_404(
        Report.objects.select_related("patient", "evaluation_case", "clinician").filter(
            clinician=request.user, patient__doctor=request.user,
        ),
        pk=report_id,
    )
    form = ReportForm(
        request.POST or None,
        instance=report,
        user=request.user,
        patient=report.patient,
    )
    if request.method == "POST" and report.status != Report.Status.SIGNED and form.is_valid():
        report = form.save(commit=False)
        action = request.POST.get("action", "save")
        report.status = Report.Status.READY if action == "ready" else Report.Status.DRAFT
        report.reviewed_at = timezone.now() if action == "ready" else report.reviewed_at
        report.save()
        messages.success(request, "Report saved for clinician review.")
        return redirect("report_detail", report_id=report.pk)
    return render_page(request, "pages/report_detail.html", "clinical_reports", {
        "report": report,
        "report_form": form,
        "board": build_evidence_board(report.evaluation_case),
    })


@login_required(login_url="login")
@doctor_required
def report_pdf(request, report_id):
    """Generate a compact A4 report without navigation or interactive controls."""
    report = get_object_or_404(Report.objects.select_related("patient", "evaluation_case", "clinician").filter(clinician=request.user, patient__doctor=request.user), pk=report_id)
    from io import BytesIO
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    board = build_evidence_board(report.evaluation_case)
    stream = BytesIO()
    document = SimpleDocTemplate(stream, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    heading = ParagraphStyle("NFHeading", parent=styles["Heading2"], textColor=HexColor("#5A3A52"), spaceBefore=10, spaceAfter=5)
    body = ParagraphStyle("NFBody", parent=styles["BodyText"], leading=14, spaceAfter=6)
    table_style = TableStyle([("GRID", (0,0), (-1,-1), .25, HexColor("#E9DDEA")), ("BACKGROUND", (0,0), (0,-1), HexColor("#F7F2F8")), ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 6)])
    cell_style = ParagraphStyle("NFCell", parent=body, spaceAfter=0)

    def cell(value):
        return Paragraph(str(value), cell_style)

    def fact_table(rows):
        return Table([[label, cell(value)] for label, value in rows], colWidths=[42*mm, 128*mm], style=table_style)

    source_line = f"{report.patient.source_dataset} demo dataset" if report.patient.is_demo else "Clinic record"
    latest_snapshot = report.patient.clinical_feature_snapshots.order_by("-recorded_date").first()
    age_display = report.patient.age or (latest_snapshot.values.get("age_at_visit") if latest_snapshot else None) or "Not recorded"
    story = [Paragraph("NeuroFuse-3D Clinical Report", styles["Title"]), Paragraph(f"Version {report.version} | {report.get_status_display()}", body), Spacer(1, 4)]
    story += [Paragraph("Patient", heading), fact_table([
        ("Identifier", report.patient.full_name),
        ("Age", age_display),
        ("Source", source_line),
        ("Evaluation date", report.evaluation_case.updated_at.strftime("%d %b %Y")),
    ])]
    for title, value in [("Reason for evaluation", report.clinical_summary), ("Findings", report.findings), ("Clinician interpretation", report.interpretation), ("Recommendations", report.recommendations), ("Follow-up", report.follow_up), ("Limitations", report.limitations or "Model evidence is research decision support and is not an autonomous diagnosis.")]:
        story += [Paragraph(title, heading), Paragraph((value or "Not recorded.").replace("\n", "<br/>"), body)]

    story += [Paragraph("Model-generated evidence", heading)]
    if board["mri"]:
        for item in board["mri"]:
            run = item.model_run
            story += [Paragraph(f"MRI &mdash; {item.scan_reference} ({item.scan_date.strftime('%d %b %Y')})", ParagraphStyle("NFSub", parent=body, fontName="Helvetica-Bold", spaceAfter=2))]
            rows = [("Result", item.get_assessment_level_display() or item.get_status_display())]
            probs = item.probabilities or {}
            if probs:
                rows.append(("Probabilities", ", ".join(f"{label.replace('_', ' ')}: {value * 100:.1f}%" if value <= 1 else f"{label.replace('_', ' ')}: {value:.1f}%" for label, value in probs.items())))
            clinical_used = {k: v for k, v in (item.clinical_data or {}).items() if k not in {"input_mode", "fixture_name", "fixture_path", "provenance"}}
            if clinical_used:
                rows.append(("Clinical inputs used", ", ".join(f"{k}={v}" for k, v in clinical_used.items())))
            if run:
                rows.append(("Model", f"{run.model_name} {run.model_version} (pipeline {run.pipeline_version})"))
                rows.append(("Provenance", f"Run {run.pk} · queued by {run.created_by.get_full_name() or run.created_by.username} · {run.created_at.strftime('%d %b %Y %H:%M')}"))
            story += [fact_table(rows), Spacer(1, 6)]
    else:
        story += [Paragraph("MRI: Not recorded.", body)]

    if settings.VOICE_SCREENING_ENABLED:
        if board["voice"]:
            for item in board["voice"]:
                run = item.model_run
                story += [Paragraph(f"Voice &mdash; {item.created_at.strftime('%d %b %Y')}", ParagraphStyle("NFSub", parent=body, fontName="Helvetica-Bold", spaceAfter=2))]
                rows = [
                    ("Result", f"{item.get_outcome_display()} ({item.probability:.1f}%)"),
                    ("Quality", f"Reliability {item.reliability_score * 100:.0f}% · feature coverage {item.feature_coverage:.0f}%" if item.reliability_score is not None else "Not recorded"),
                    ("Transcript", humanize_transcript_source(item.transcript_source)),
                ]
                if item.age or item.sex or item.mmse:
                    rows.append(("Clinical inputs used", f"age={item.age}, sex={item.sex}, MMSE={item.mmse}"))
                if run:
                    display_version = run.model_version if run.model_version and not run.model_version.endswith((".py", ".pkl", ".json")) else "configured runtime"
                    rows.append(("Model", f"{run.model_name} ({display_version})"))
                    rows.append(("Provenance", f"Run {run.pk} · queued by {run.created_by.get_full_name() or run.created_by.username} · {run.created_at.strftime('%d %b %Y %H:%M')}"))
                story += [fact_table(rows), Spacer(1, 6)]
        else:
            story += [Paragraph("Voice: Not recorded.", body)]

    story += [Paragraph("Report provenance", heading), Paragraph(f"Report version {report.version}; reviewer {report.clinician.get_full_name() or report.clinician.username}; signed {report.signed_at.strftime('%d %b %Y') if report.signed_at else 'not signed'}.", body)]
    document.build(story)
    response = HttpResponse(stream.getvalue(), content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="neurofuse-report-{report.pk}-v{report.version}.pdf"'
    return response


@login_required(login_url="login")
@doctor_required
@require_POST
def report_sign(request, report_id):
    report = get_object_or_404(
        Report.objects.filter(clinician=request.user, patient__doctor=request.user), pk=report_id,
    )
    if report.status == Report.Status.SIGNED:
        messages.info(request, "This report is already signed and immutable.")
    elif not report.interpretation.strip():
        messages.error(request, "Add the clinician interpretation before signing the report.")
    else:
        report.status = Report.Status.SIGNED
        report.signed_at = timezone.now()
        report.reviewed_at = report.reviewed_at or timezone.now()
        report.save()
        messages.success(request, "Report signed and locked.")
    return redirect("report_detail", report_id=report.pk)


@login_required(login_url="login")
@doctor_required
def patient_edit(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    if request.method == "POST":
        form = PatientRecordForm(request.POST, instance=patient)
        if form.is_valid():
            form.save()
            messages.success(request, "Patient record updated.")
            return redirect("patient_detail", patient_id=patient.pk)
        messages.error(request, "Please correct the errors below.")
    else:
        form = PatientRecordForm(instance=patient)

    return render_page(
        request,
        "pages/patient_form.html",
        "patients",
        {"form": form, "is_edit": True, "patient": patient},
    )


@login_required(login_url="login")
@doctor_required
def report_create(request, patient_id):
    patient = get_object_or_404(doctor_patients(request.user), pk=patient_id)
    form = ReportForm(request.POST or None, user=request.user, patient=patient)
    if request.method == "POST" and form.is_valid():
        report = form.save(commit=False)
        report.patient = patient
        report.clinician = request.user
        report.status = Report.Status.DRAFT
        report.save()
        messages.success(request, "Draft report created for clinician review.")
        return redirect("patient_detail", patient_id=patient.pk)
    return render_page(
        request,
        "pages/report_form.html",
        "clinical_reports",
        {"form": form, "patient": patient},
    )


# ---------------------------------------------------------------------------
# Clinician reports, analytics and schedule
#
# These back the reports/analytics panes of NeuroFuse3D/dashboard.html. Every
# query is scoped through doctor_patients() or visible_appointments() - a
# clinician must never see another clinician's caseload.
# ---------------------------------------------------------------------------

# Maps a stored assessment value onto the CSS modifier used by the badges.
BAND_CSS = {
    MRICase.AssessmentLevel.NON_IMPAIRED: "none",
    MRICase.AssessmentLevel.IMPAIRED: "early",
    Patient.Stage.NON_DEMENTED: "none",
    Patient.Stage.EARLY_IMPAIRMENT: "early",
    Patient.Stage.DEMENTIA: "severe",
    Patient.Stage.PENDING: "pending",
}


@login_required(login_url="login")
@doctor_required
def clinical_reports(request):
    """Every screening result across this clinician's patients, newest first.

    Flattens the two result types into one timeline. They are separate models
    because they answer different questions - voice is binary-with-abstain,
    MRI is a three-way severity assessment - so the shared shape is built here
    rather than by forcing them into one table.
    """
    patients = doctor_patients(request.user)
    patient_ids = list(patients.values_list("id", flat=True))
    linked_user_ids = [uid for uid in patients.values_list("user_id", flat=True) if uid]
    search = (request.GET.get("q") or "").strip()
    report_status = (request.GET.get("status") or "").strip()
    reports = Report.objects.filter(
        clinician=request.user,
        patient_id__in=patient_ids,
    ).select_related("patient", "evaluation_case", "clinician")
    if search:
        reports = reports.filter(patient__full_name__icontains=search)
    if report_status in dict(Report.Status.choices):
        reports = reports.filter(status=report_status)

    rows = []

    for report in Report.objects.filter(patient_id__in=patient_ids).select_related(
        "patient", "clinician"
    ):
        rows.append({
            "date": report.updated_at,
            "patient": report.patient.full_name,
            "modality": "Clinical report",
            "result": report.get_status_display(),
            "confidence": "Clinician review",
            "band": "pending" if report.status != Report.Status.SIGNED else "none",
            "url": None,
        })

    voice_qs = VoiceScreening.objects.filter(
        Q(patient_id__in=patient_ids) | Q(patient__isnull=True, user_id__in=linked_user_ids)
    ).select_related("patient", "user")
    for screening in voice_qs:
        rows.append({
            "date": screening.created_at,
            "patient": screening.patient.full_name if screening.patient else (
                screening.user.get_username() if screening.user else "Unknown"
            ),
            "modality": "Voice",
            "result": screening.get_outcome_display(),
            "confidence": f"{screening.probability:.1f}%",
            "band": "none" if screening.outcome == VoiceScreening.Outcome.UNLIKELY
                    else "severe" if screening.outcome == VoiceScreening.Outcome.LIKELY
                    else "pending",
            "url": None,
        })

    mri_qs = MRICase.objects.filter(
        Q(patient_id__in=patient_ids)
        | Q(patient__isnull=True, user_id__in=linked_user_ids)
    ).select_related("patient", "user")
    for case in mri_qs:
        rows.append({
            "date": case.scan_date,
            "patient": case.patient.full_name if case.patient else (
                case.user.get_username() if case.user else "Unknown"
            ),
            "modality": "MRI",
            "result": case.get_assessment_level_display() or "Pending review",
            "confidence": (
                f"{max(case.probabilities.values()) * 100:.1f}%"
                if case.probabilities else "—"
            ),
            "band": BAND_CSS.get(case.assessment_level, "pending"),
            "url": reverse("mri_case_detail", args=[case.pk]),
        })

    # Dates and datetimes both appear here; sort on a date so they compare.
    rows.sort(key=lambda r: r["date"].date() if hasattr(r["date"], "date") else r["date"],
              reverse=True)

    return render_page(
        request,
        "pages/clinical_reports.html",
        "clinical_reports",
        {
            "rows": rows,
            "reports": reports,
            "search": search,
            "active_report_status": report_status,
            "report_status_choices": Report.Status.choices,
            "total_count": len(rows),
            "patient_count": len(patient_ids),
        },
    )


@login_required(login_url="login")
@doctor_required
def clinical_analytics(request):
    """Caseload breakdown for this clinician."""
    patients = doctor_patients(request.user)
    total = patients.count()

    counts = dict(patients.values_list("stage").annotate(n=Count("id")))
    bands = []
    for value, label in Patient.Stage.choices:
        n = counts.get(value, 0)
        bands.append({
            "label": label,
            "css": BAND_CSS.get(value, "pending"),
            "count": n,
            "pct": round(n / total * 100) if total else 0,
        })

    linked_user_ids = [uid for uid in patients.values_list("user_id", flat=True) if uid]
    voice_total = VoiceScreening.objects.filter(
        Q(patient__in=patients) | Q(patient__isnull=True, user_id__in=linked_user_ids)
    ).count()
    mri_total = MRICase.objects.filter(
        Q(patient__in=patients)
        | Q(patient__isnull=True, user_id__in=linked_user_ids)
    ).count()

    modalities = [
        {"label": "Voice screening", "count": voice_total},
        {"label": "MRI", "count": mri_total},
    ]
    screened = patients.exclude(stage=Patient.Stage.PENDING).count()

    return render_page(
        request,
        "pages/clinical_analytics.html",
        "clinical_analytics",
        {
            "total": total,
            "bands": bands,
            "modalities": modalities,
            "screened": screened,
            "pending": total - screened,
            "linked_accounts": len(linked_user_ids),
        },
    )


@login_required(login_url="login")
@doctor_required
def doctor_schedule(request):
    """The clinician's own upcoming appointments.

    The data layer has supported this since Appointment.doctor was added; this
    is the first view to surface it.
    """
    today = timezone.localdate()
    upcoming = Appointment.objects.filter(
        doctor=request.user,
        appointment_date__gte=today,
        status__in=ACTIVE_APPOINTMENT_STATUSES,
    ).order_by("appointment_date", "appointment_time")
    past = Appointment.objects.filter(
        doctor=request.user, appointment_date__lt=today
    ).order_by("-appointment_date")[:10]

    by_day = {}
    for appointment in upcoming:
        by_day.setdefault(appointment.appointment_date, []).append(appointment)

    return render_page(
        request,
        "pages/doctor_schedule.html",
        "doctor_schedule",
        {
            "days": sorted(by_day.items()),
            "upcoming_count": upcoming.count(),
            "past": past,
            "today": today,
            "appointment_status_choices": Appointment.Status.choices,
        },
    )


@doctor_required
def clinical_assistant(request):
    if request.method == "POST":
        question = request.POST.get("question", "").strip()
        answer = ""
        if question:
            ChatMessage.objects.create(
                user=request.user,
                role=ChatMessage.Role.USER,
                category=ChatMessage.Category.CLINICAL,
                message=question,
            )
            answer = answer_clinician(request.user, question) or CLINICAL_ASSISTANT_FALLBACK
            log_bot_message(request.user, answer, ChatMessage.Category.CLINICAL)
        if request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"ok": True, "question": question, "answer": answer})
        return redirect("clinical_assistant")

    return render_page(
        request,
        "pages/clinical_assistant.html",
        "clinical_assistant",
        {
            "history": ChatMessage.objects.filter(
                user=request.user, category=ChatMessage.Category.CLINICAL
            ).order_by("created_at", "id"),
            "patient_count": doctor_patients(request.user).count(),
            "welcome": CLINICIAN_WELCOME,
        },
    )


@login_required(login_url="login")
def patient_dashboard(request):
    """Explicit patient landing page; doctors keep the clinician dashboard."""
    if is_doctor(request.user):
        return redirect("dashboard")
    return dashboard(request, current_page="patient_dashboard")


@login_required(login_url="login")
def patient_reports(request):
    """Patient-facing view of released clinical reports and saved model outputs."""
    if is_doctor(request.user):
        return redirect("clinical_reports")

    patient = Patient.objects.filter(user=request.user).select_related("doctor").first()
    patient_filter = Q(patient=patient) if patient else Q(pk__in=[])
    user_filter = Q(patient__isnull=True, user=request.user)

    mri_cases = MRICase.objects.filter(
        patient_filter | user_filter,
        status=MRICase.Status.COMPLETE,
        model_run__status=ModelRun.Status.COMPLETE,
        model_run__patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
    ).select_related("patient", "user", "model_run", "model_run__patient_reviewed_by")[:20]
    voice_screenings = VoiceScreening.objects.filter(
        patient_filter | user_filter,
        model_run__status=ModelRun.Status.COMPLETE,
        model_run__patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
    ).select_related("patient", "user", "model_run", "model_run__patient_reviewed_by")[:20]
    reports = _patient_released_reports(request.user)[:20]

    return render_page(
        request,
        "pages/patient_reports.html",
        "patient_reports",
        {
            "patient": patient,
            "mri_cases": mri_cases,
            "voice_screenings": voice_screenings,
            "reports": reports,
        },
    )


def _patient_released_reports(user):
    """Expose only the signed report associated with an active clinician release."""
    runs = ModelRun.objects.filter(
        patient__user=user, status=ModelRun.Status.COMPLETE,
        patient_review_status=ModelRun.PatientReviewStatus.RELEASED,
    ).select_related("patient_reviewed_by")
    report_ids = set()
    for run in runs:
        reports = Report.objects.filter(patient_id=run.patient_id,
                                        evaluation_case_id=run.evaluation_case_id,
                                        clinician_id=run.patient_reviewed_by_id,
                                        status=Report.Status.SIGNED)
        selected_id = run.output_payload.get("released_report_id")
        if selected_id:
            report_ids.update(reports.filter(pk=selected_id).values_list("pk", flat=True))
        elif run.patient_reviewed_at:
            # Releases made before report linking was added retain their signed version.
            reports = reports.filter(signed_at__lte=run.patient_reviewed_at)
            if run.finished_at:
                reports = reports.filter(signed_at__gte=run.finished_at)
            report = reports.order_by("-signed_at", "-version").first()
            if report:
                report_ids.add(report.pk)
    return Report.objects.filter(pk__in=report_ids).select_related("patient", "clinician", "evaluation_case")


@login_required(login_url="login")
@require_GET
def patient_report_detail(request, report_id):
    report = get_object_or_404(_patient_released_reports(request.user), pk=report_id)
    response = render_page(request, "pages/patient_report_detail.html", "patient_reports", {"report": report})
    response["Cache-Control"] = "private, no-store"
    return response


@login_required(login_url="login")
@doctor_required
@require_POST
def model_run_patient_release(request, run_id):
    run = get_object_or_404(
        ModelRun.objects.select_related("patient", "created_by"),
        Q(patient__doctor=request.user) | Q(patient__isnull=True, created_by=request.user),
        pk=run_id,
    )
    action = request.POST.get("action", "").strip().lower()
    if action not in {"release", "withhold"}:
        return HttpResponse("Unknown review action.", status=400)
    try:
        mri_case = run.mri_case
    except MRICase.DoesNotExist:
        mri_case = None
    signed_report = _signed_report_covering_mri_run(run, request.user) if mri_case else None
    if action == "release" and run.status != ModelRun.Status.COMPLETE:
        messages.error(request, "Only completed model results can be released to a patient.")
    elif action == "release" and mri_case and not signed_report:
        messages.error(
            request,
            "Complete and sign the clinician MRI report before releasing the AI result.",
        )
    else:
        previous_status = run.patient_review_status
        run.patient_review_status = (
            ModelRun.PatientReviewStatus.RELEASED
            if action == "release"
            else ModelRun.PatientReviewStatus.WITHHELD
        )
        run.patient_reviewed_by = request.user
        run.patient_reviewed_at = timezone.now()
        run.patient_review_note = request.POST.get("review_note", "").strip()[:2000]
        if signed_report and action == "release":
            run.output_payload = {**run.output_payload, "released_report_id": signed_report.pk}
        elif action == "withhold":
            run.output_payload = {key: value for key, value in run.output_payload.items()
                                  if key != "released_report_id"}
        run.save(update_fields=[
            "patient_review_status",
            "patient_reviewed_by",
            "patient_reviewed_at",
            "patient_review_note",
            "output_payload",
        ])
        AuditEvent.objects.create(
            actor=request.user,
            event_type=(
                "model_result_released"
                if action == "release"
                else "model_result_withheld"
            ),
            object_type="ModelRun",
            object_id=str(run.pk),
            metadata={
                "modality": run.modality,
                "previous_status": previous_status,
                "new_status": run.patient_review_status,
            },
        )
        messages.success(
            request,
            "Result released to the patient."
            if action == "release"
            else "Result withheld from the patient.",
        )

    if mri_case is not None:
        return redirect("mri_case_detail", case_id=mri_case.pk)
    return redirect("screening_review_queue")


@login_required(login_url="login")
@doctor_required
@require_POST
def appointment_status_update(request, appointment_id):
    appointment = get_object_or_404(Appointment, pk=appointment_id, doctor=request.user)
    form = AppointmentStatusForm(request.POST, instance=appointment)
    if not form.is_valid():
        messages.error(request, "Choose a valid appointment status.")
        return redirect("doctor_schedule")
    form.save()
    messages.success(request, f"Appointment marked {appointment.get_status_display().lower()}.")
    return redirect("doctor_schedule")
