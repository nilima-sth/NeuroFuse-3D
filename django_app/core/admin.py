from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import User

from .models import (
    Appointment,
    CareAlert,
    CareProfile,
    ChatMessage,
    CognitiveGameResult,
    DoctorProfile,
    DoctorVisit,
    CognitiveAssessment,
    ClinicalReview,
    ConsentRecord,
    AuditEvent,
    EvaluationCase,
    FunctionalAssessment,
    HealthNote,
    InferenceJob,
    MemoryTestResult,
    MRICase,
    Patient,
    Reminder,
    Report,
    MedicalHistory,
    ModelRun,
    UserProfile,
    VoiceScreening,
    WellnessEntry,
)


for _model in (
    EvaluationCase, MedicalHistory, FunctionalAssessment, CognitiveAssessment,
    ModelRun, ClinicalReview, Report, ConsentRecord, AuditEvent,
):
    admin.site.register(_model)


@admin.register(Appointment)
class AppointmentAdmin(admin.ModelAdmin):
    list_display = (
        "patient_name",
        "appointment_date",
        "appointment_time",
        "time_window",
        "status",
        "email",
    )
    list_filter = ("status", "time_window", "appointment_date")
    search_fields = ("patient_name", "email")


@admin.register(WellnessEntry)
class WellnessEntryAdmin(admin.ModelAdmin):
    list_display = ("entry_date", "mood", "wellness_score", "sleep_hours", "walk_minutes")
    list_filter = ("mood", "entry_date")
    search_fields = ("notes",)


@admin.register(MRICase)
class MRICaseAdmin(admin.ModelAdmin):
    list_display = ("scan_reference", "patient", "scan_date", "status", "assessment_level")
    list_filter = ("status", "assessment_level", "scan_date")
    search_fields = ("scan_reference", "findings_summary")
    raw_id_fields = ("user", "patient")


@admin.register(InferenceJob)
class InferenceJobAdmin(admin.ModelAdmin):
    list_display = ("id", "job_type", "status", "attempts", "available_at", "updated_at")
    list_filter = ("job_type", "status")
    readonly_fields = ("id", "created_at", "updated_at", "started_at", "finished_at")
    raw_id_fields = ("mri_case",)


@admin.register(Reminder)
class ReminderAdmin(admin.ModelAdmin):
    list_display = ("title", "reminder_type", "reminder_at", "is_completed")
    list_filter = ("reminder_type", "is_completed")
    search_fields = ("title", "notes")


@admin.register(DoctorVisit)
class DoctorVisitAdmin(admin.ModelAdmin):
    list_display = ("doctor_name", "visit_date", "visited", "next_checkup")
    list_filter = ("visited", "visit_date")
    search_fields = ("doctor_name", "advice", "notes")


@admin.register(CareProfile)
class CareProfileAdmin(admin.ModelAdmin):
    list_display = (
        "patient_name",
        "doctor_name",
        "caregiver_name",
        "family_contact_name",
        "alert_threshold",
    )
    search_fields = ("patient_name", "doctor_name", "caregiver_name", "family_contact_name")


@admin.register(CareAlert)
class CareAlertAdmin(admin.ModelAdmin):
    list_display = ("alert_type", "is_active", "created_at")
    list_filter = ("alert_type", "is_active")
    search_fields = ("message",)


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ("role", "category", "concern_score", "created_at")
    list_filter = ("role", "category")
    search_fields = ("message",)


@admin.register(MemoryTestResult)
class MemoryTestResultAdmin(admin.ModelAdmin):
    list_display = ("test_type", "is_correct", "score", "created_at")
    list_filter = ("test_type", "is_correct")
    search_fields = ("prompt", "user_answer")


@admin.register(CognitiveGameResult)
class CognitiveGameResultAdmin(admin.ModelAdmin):
    list_display = ("game_type", "is_successful", "score", "created_at")
    list_filter = ("game_type", "is_successful")
    search_fields = ("challenge", "user_response")


@admin.register(HealthNote)
class HealthNoteAdmin(admin.ModelAdmin):
    list_display = ("title", "note_type", "created_at")
    list_filter = ("note_type",)
    search_fields = ("title", "details")


@admin.register(DoctorProfile)
class DoctorProfileAdmin(admin.ModelAdmin):
    list_display = ("display_name", "specialty", "hospital", "accepting_patients", "user")
    list_filter = ("accepting_patients", "specialty")
    search_fields = ("display_name", "specialty", "hospital")
    raw_id_fields = ("user",)


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("full_name", "doctor", "stage", "last_visit", "user")
    list_filter = ("stage", "doctor")
    search_fields = ("full_name", "email", "phone")
    raw_id_fields = ("doctor", "user")


class UserProfileInline(admin.StackedInline):
    model = UserProfile
    can_delete = False
    verbose_name_plural = "Profile"
    fields = ("role", "full_name", "approved")


class UserAdmin(BaseUserAdmin):
    """Stock user admin plus the role profile.

    This is where doctor accounts are made: create the user, then set their
    profile role to Doctor. Public signup can only ever create patients.
    """

    inlines = [UserProfileInline]
    list_display = (
        "username", "email", "first_name", "last_name", "get_role", "is_staff",
    )
    list_filter = BaseUserAdmin.list_filter + ("profile__role",)

    @admin.display(description="Role", ordering="profile__role")
    def get_role(self, obj):
        profile = getattr(obj, "profile", None)
        return profile.get_role_display() if profile else "-"


admin.site.unregister(User)
admin.site.register(User, UserAdmin)


@admin.register(VoiceScreening)
class VoiceScreeningAdmin(admin.ModelAdmin):
    list_display = ("created_at", "user", "patient", "outcome", "probability", "source")
    list_filter = ("outcome", "source", "created_at")
    search_fields = ("user__username", "user__email", "patient__full_name")
    raw_id_fields = ("user", "patient")
    readonly_fields = ("created_at",)
