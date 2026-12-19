import logging
import uuid
from pathlib import Path

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Q
from django.utils import timezone

logger = logging.getLogger(__name__)


def profile_avatar_upload_path(instance, filename):
    """Use opaque media filenames so account names are not exposed in paths."""
    extension = Path(filename).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        extension = ".img"
    return f"profile_photos/{uuid.uuid4().hex}{extension}"


class Appointment(models.Model):
    class TimeWindow(models.TextChoices):
        MORNING = "morning", "Morning"
        AFTERNOON = "afternoon", "Afternoon"
        EVENING = "evening", "Evening"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        CONFIRMED = "confirmed", "Confirmed"
        COMPLETED = "completed", "Completed"
        CANCELLED = "cancelled", "Cancelled"

    # Who booked it. Null for records created before accounts existed, or by
    # a clinician on behalf of someone with no account.
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL,
        related_name="appointments", null=True, blank=True,
    )
    # The clinical record, when one exists.
    patient = models.ForeignKey(
        "Patient", on_delete=models.SET_NULL,
        related_name="appointments", null=True, blank=True,
    )
    # The clinician. This is what makes "my schedule" expressible - the
    # free-text doctor_name below cannot be filtered on reliably and is kept
    # only as a display fallback for rows with no linked account.
    doctor = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL,
        related_name="doctor_appointments", null=True, blank=True,
    )

    patient_name = models.CharField(max_length=120)
    email = models.EmailField()
    doctor_name = models.CharField(max_length=120, blank=True)
    appointment_date = models.DateField()
    appointment_time = models.TimeField(blank=True, null=True)
    time_window = models.CharField(
        max_length=20,
        choices=TimeWindow.choices,
        default=TimeWindow.MORNING,
    )
    notes = models.TextField(blank=True)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["appointment_date", "appointment_time", "time_window", "-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["doctor", "appointment_date", "time_window"],
                condition=Q(
                    doctor__isnull=False,
                    status__in=["pending", "confirmed"],
                ),
                name="unique_active_doctor_date_window",
            )
        ]

    def __str__(self):
        return f"{self.patient_name} - {self.appointment_date}"


class WellnessEntry(models.Model):
    class Mood(models.TextChoices):
        CALM = "calm", "Calm"
        FOCUSED = "focused", "Focused"
        TIRED = "tired", "Tired"
        ANXIOUS = "anxious", "Anxious"
        ENERGETIC = "energetic", "Energetic"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="wellness_entries",
    )
    entry_date = models.DateField(default=timezone.localdate)
    mood = models.CharField(max_length=20, choices=Mood.choices, default=Mood.CALM)
    sleep_hours = models.DecimalField(
        max_digits=4,
        decimal_places=1,
        validators=[MinValueValidator(0), MaxValueValidator(24)],
    )
    hydration_glasses = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(20)]
    )
    walk_minutes = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(300)]
    )
    wellness_score = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(100)]
    )
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-entry_date", "-created_at"]
        verbose_name_plural = "wellness entries"

    def __str__(self):
        return f"{self.entry_date} - {self.get_mood_display()}"


class CareProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="care_profile",
    )
    patient_name = models.CharField(max_length=120, default="Patient")
    caregiver_name = models.CharField(max_length=120, blank=True)
    caregiver_contact = models.CharField(max_length=80, blank=True)
    family_contact_name = models.CharField(max_length=120, blank=True)
    family_contact = models.CharField(max_length=80, blank=True)
    doctor_name = models.CharField(max_length=120, blank=True)
    doctor_contact = models.CharField(max_length=80, blank=True)
    next_checkup = models.DateTimeField(blank=True, null=True)
    doctor_advice = models.TextField(blank=True)
    home_address = models.CharField(max_length=255, blank=True)
    clinic_address = models.CharField(max_length=255, blank=True)
    hospital_address = models.CharField(max_length=255, blank=True)
    alert_threshold = models.PositiveSmallIntegerField(default=3)
    repeated_forgetfulness_count = models.PositiveSmallIntegerField(default=0)
    confusion_count = models.PositiveSmallIntegerField(default=0)
    repeated_question_count = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.patient_name


class ChatMessage(models.Model):
    class Role(models.TextChoices):
        USER = "user", "User"
        BOT = "bot", "Bot"

    class Category(models.TextChoices):
        GENERAL = "general", "General"
        MEMORY = "memory", "Memory"
        REMINDER = "reminder", "Reminder"
        DOCTOR = "doctor", "Doctor"
        MOOD = "mood", "Mood"
        ALERT = "alert", "Alert"
        GAME = "game", "Game"
        FAQ = "faq", "FAQ"
        LOCATION = "location", "Location"
        EMERGENCY = "emergency", "Emergency"
        CLINICAL = "clinical", "Clinical assistant"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="chat_messages",
        blank=True,
        null=True,
    )
    role = models.CharField(max_length=10, choices=Role.choices)
    category = models.CharField(
        max_length=20,
        choices=Category.choices,
        default=Category.GENERAL,
    )
    message = models.TextField()
    concern_score = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self):
        return f"{self.get_role_display()}: {self.message[:40]}"


class Reminder(models.Model):
    class ReminderType(models.TextChoices):
        MEDICINE = "medicine", "Medicine"
        MEAL = "meal", "Meal"
        SLEEP = "sleep", "Sleep"
        ROUTINE = "routine", "Routine Task"
        EXERCISE = "exercise", "Memory Exercise"
        APPOINTMENT = "appointment", "Appointment"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="reminders",
        blank=True,
        null=True,
    )
    class Recurrence(models.TextChoices):
        ONCE = "once", "One-off"
        DAILY = "daily", "Every day"
        WEEKDAYS = "weekdays", "Weekdays only"
        WEEKLY = "weekly", "Every week"

    reminder_type = models.CharField(max_length=20, choices=ReminderType.choices)
    title = models.CharField(max_length=140)
    reminder_at = models.DateTimeField()
    recurrence = models.CharField(
        max_length=20, choices=Recurrence.choices, default=Recurrence.ONCE,
        help_text="How often this repeats. The design's \"Daily at 8:00 PM\" copy needs this.",
    )
    notes = models.TextField(blank=True)
    is_completed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["is_completed", "reminder_at", "-created_at"]

    def __str__(self):
        return self.title

    @property
    def schedule_label(self):
        """Human phrasing for the reminder's timing, e.g. "Daily at 8:00 PM"."""
        local_value = timezone.localtime(self.reminder_at)
        time_text = local_value.strftime("%I:%M %p").lstrip("0")
        if self.recurrence == self.Recurrence.DAILY:
            return f"Daily at {time_text}"
        if self.recurrence == self.Recurrence.WEEKDAYS:
            return f"Weekdays at {time_text}"
        if self.recurrence == self.Recurrence.WEEKLY:
            day = timezone.localtime(self.reminder_at).strftime("%A")
            return f"Every {day} at {time_text}"
        date_text = local_value.strftime("%b %d").replace(" 0", " ")
        return f"{date_text} at {time_text}"

    @property
    def is_recurring(self):
        return self.recurrence != self.Recurrence.ONCE


class DoctorVisit(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="doctor_visits",
    )
    visit_date = models.DateField(default=timezone.localdate)
    visited = models.BooleanField(default=True)
    doctor_name = models.CharField(max_length=120)
    advice = models.TextField(blank=True)
    next_checkup = models.DateTimeField(blank=True, null=True)
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-visit_date", "-created_at"]

    def __str__(self):
        return f"{self.doctor_name} - {self.visit_date}"


class MemoryTestResult(models.Model):
    class TestType(models.TextChoices):
        ORIENTATION = "orientation", "Orientation"
        WORD_RECALL = "word_recall", "Word Recall"
        RECENT_MEAL = "recent_meal", "Recent Meal Recall"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="memory_results",
    )
    test_type = models.CharField(max_length=20, choices=TestType.choices)
    prompt = models.CharField(max_length=255)
    expected_answer = models.CharField(max_length=255, blank=True)
    user_answer = models.CharField(max_length=255, blank=True)
    is_correct = models.BooleanField(default=False)
    score = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.get_test_type_display()} - {self.created_at:%Y-%m-%d}"


class CognitiveGameResult(models.Model):
    class GameType(models.TextChoices):
        MATCHING = "matching", "Matching"
        WORD_RECALL = "word_recall", "Word Recall"
        NUMBER_SEQUENCE = "number_sequence", "Number Sequence"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="game_results",
    )
    game_type = models.CharField(max_length=20, choices=GameType.choices)
    challenge = models.CharField(max_length=255)
    user_response = models.CharField(max_length=255, blank=True)
    is_successful = models.BooleanField(default=False)
    score = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.get_game_type_display()} - {self.created_at:%Y-%m-%d}"


class HealthNote(models.Model):
    class NoteType(models.TextChoices):
        DAILY = "daily", "Daily Health"
        DOCTOR = "doctor", "Doctor Recommendation"
        MOOD = "mood", "Mood Note"
        SAFETY = "safety", "Safety Note"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="health_notes",
    )
    note_type = models.CharField(max_length=20, choices=NoteType.choices)
    title = models.CharField(max_length=140)
    details = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title


class CareAlert(models.Model):
    class AlertType(models.TextChoices):
        MEMORY = "memory", "Memory Concern"
        CONFUSION = "confusion", "Confusion"
        MOOD = "mood", "Mood Change"
        REPETITION = "repetition", "Repeated Question"
        EMERGENCY = "emergency", "Emergency"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="care_alerts",
    )
    alert_type = models.CharField(max_length=20, choices=AlertType.choices)
    message = models.TextField()
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.get_alert_type_display()} - {self.created_at:%Y-%m-%d}"


class MRICase(models.Model):
    class Status(models.TextChoices):
        UPLOADED = "uploaded", "Uploaded"
        PROCESSING = "processing", "Processing"
        COMPLETE = "complete", "Complete"
        FLAGGED = "flagged", "Needs Review"

    class AssessmentLevel(models.TextChoices):
        NON_IMPAIRED = "non_impaired", "Non-impaired (CDR = 0)"
        IMPAIRED = "impaired", "Impaired (CDR ≥ 0.5)"
        NON_DEMENTED = "non_demented", "Non-Demented"
        EARLY_IMPAIRMENT = "early_impairment", "Early Impairment"
        DEMENTIA = "dementia", "Dementia (CDR ≥ 1)"

    scan_reference = models.CharField(max_length=100, unique=True)
    scan_date = models.DateField()
    scan_file = models.FileField(upload_to="mri_scans/")
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.UPLOADED)
    assessment_level = models.CharField(max_length=20, choices=AssessmentLevel.choices, blank=True)
    probabilities = models.JSONField(default=dict, blank=True)
    clinical_data = models.JSONField(default=dict, blank=True)
    findings_summary = models.TextField(blank=True)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, blank=True, null=True,
        on_delete=models.CASCADE, related_name="mri_cases",
    )
    patient = models.ForeignKey(
        "Patient",
        blank=True,
        null=True,
        on_delete=models.SET_NULL,
        related_name="mri_cases",
        help_text="The patient record assessed by this scan.",
    )
    evaluation_case = models.ForeignKey(
        "EvaluationCase", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="mri_cases",
    )
    model_run = models.OneToOneField(
        "ModelRun", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="mri_case",
    )

    class Meta:
        ordering = ["-scan_date"]

    def __str__(self):
        return f"MRICase {self.scan_reference} ({self.get_status_display()})"


class UserProfile(models.Model):
    """Per-user role and identity details.

    Kept as a companion to the stock ``User`` model rather than a custom user
    model so the existing database and migrations stay intact. The role stored
    here is the single source of truth for authorisation - never trust a role
    supplied by the client.
    """

    class Role(models.TextChoices):
        DOCTOR = "doctor", "Doctor"
        PATIENT = "patient", "Patient"

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="profile",
    )
    role = models.CharField(max_length=20, choices=Role.choices, default=Role.PATIENT)
    full_name = models.CharField(max_length=150, blank=True)
    phone = models.CharField(max_length=40, blank=True)
    avatar = models.ImageField(upload_to=profile_avatar_upload_path, blank=True)
    # Doctor-only views require this flag as well as the doctor role.
    approved = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    @property
    def is_doctor(self):
        return self.role == self.Role.DOCTOR

    @property
    def is_patient(self):
        return self.role == self.Role.PATIENT

    def __str__(self):
        return f"{self.user.get_username()} ({self.get_role_display()})"


class Patient(models.Model):
    """A clinician-managed patient record.

    Two creation paths are supported deliberately:

    1. A doctor creates the record from the clinical dashboard for someone who
       has no account (the common case - the record exists before, or instead
       of, a login).
    2. The record is later linked to a real ``User`` if that person signs up,
       via the nullable ``user`` field, so the patient can see their own data.

    ``doctor`` is the assignment: a clinician only ever sees the patients
    assigned to them. Always filter by it in clinical views - see
    ``docs/authentication-and-database.md``.
    """

    class Stage(models.TextChoices):
        """Mirrors ``MRICase.AssessmentLevel`` exactly, plus ``PENDING``.

        These are the three clinical-facing classes produced by the MRI
        adapter. The frozen legacy artifact's third output is normalized to
        ``DEMENTIA`` at the inference boundary because it includes CDR 1.
        """

        PENDING = "pending", "Awaiting assessment"
        NON_DEMENTED = "non_demented", "Non-Demented"
        EARLY_IMPAIRMENT = "early_impairment", "Early Impairment"
        DEMENTIA = "dementia", "Dementia (CDR ≥ 1)"

    class Sex(models.TextChoices):
        MALE = "male", "Male"
        FEMALE = "female", "Female"
        UNKNOWN = "unknown", "Unknown / not recorded"

    doctor = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="patients",
        help_text="The clinician this patient is assigned to.",
    )
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        related_name="patient_record",
        null=True,
        blank=True,
        help_text="Linked account, if this patient has signed up.",
    )

    full_name = models.CharField(max_length=150)
    email = models.EmailField(blank=True)
    phone = models.CharField(max_length=40, blank=True)
    date_of_birth = models.DateField(null=True, blank=True)
    sex = models.CharField(max_length=20, choices=Sex.choices, default=Sex.UNKNOWN)
    stage = models.CharField(
        max_length=20, choices=Stage.choices, default=Stage.PENDING,
    )
    notes = models.TextField(blank=True)
    is_demo = models.BooleanField(default=False, db_index=True)
    source_dataset = models.CharField(max_length=80, blank=True)
    external_subject_id = models.CharField(max_length=100, blank=True)
    last_visit = models.DateField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["full_name"]
        indexes = [models.Index(fields=["doctor", "full_name"])]

    def __str__(self):
        return self.full_name

    @property
    def age(self):
        if not self.date_of_birth:
            return None
        today = timezone.localdate()
        born = self.date_of_birth
        return today.year - born.year - ((today.month, today.day) < (born.month, born.day))

    @property
    def has_account(self):
        return self.user_id is not None


class ClinicalFeatureSnapshot(models.Model):
    """Reusable, source-aware clinical inputs; unknown values stay absent."""

    patient = models.ForeignKey(Patient, on_delete=models.CASCADE, related_name="clinical_feature_snapshots")
    evaluation_case = models.ForeignKey(
        "EvaluationCase", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="clinical_feature_snapshots",
    )
    source = models.CharField(max_length=80, default="clinician")
    recorded_date = models.DateField(null=True, blank=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True,
        related_name="clinical_feature_snapshots",
    )
    source_dataset = models.CharField(max_length=80, blank=True)
    external_subject_id = models.CharField(max_length=100, blank=True)
    values = models.JSONField(default=dict, blank=True)
    research_metadata = models.JSONField(default=dict, blank=True)
    raw_source_payload = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-recorded_date", "-created_at"]
        indexes = [
            models.Index(fields=["patient", "-recorded_date"]),
            models.Index(fields=["source_dataset", "external_subject_id"]),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["patient", "source", "source_dataset", "external_subject_id"],
                name="unique_patient_clinical_snapshot_source",
            )
        ]


class EvaluationCase(models.Model):
    """One longitudinal episode of cognitive evaluation for a patient."""

    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        INTAKE = "intake", "Intake"
        ASSESSMENT = "assessment", "Assessment in progress"
        INVESTIGATIONS = "investigations", "Awaiting investigations"
        REVIEW = "review", "Ready for review"
        REVIEWED = "reviewed", "Reviewed"
        REPORT_ISSUED = "report_issued", "Report issued"
        FOLLOW_UP = "follow_up", "Follow-up"
        CLOSED = "closed", "Closed"

    patient = models.ForeignKey(
        "Patient", on_delete=models.PROTECT, related_name="evaluation_cases",
    )
    primary_clinician = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT,
        related_name="evaluation_cases", limit_choices_to={"profile__role": "doctor"},
    )
    status = models.CharField(max_length=24, choices=Status.choices, default=Status.DRAFT)
    referral_source = models.CharField(max_length=160, blank=True)
    referral_reason = models.TextField(blank=True)
    presenting_concern = models.TextField(blank=True)
    symptom_onset = models.DateField(null=True, blank=True)
    symptom_course = models.TextField(blank=True)
    informant_name = models.CharField(max_length=150, blank=True)
    informant_relationship = models.CharField(max_length=80, blank=True)
    preferred_language = models.CharField(max_length=80, blank=True)
    interpreter_required = models.BooleanField(default=False)
    education_years = models.DecimalField(max_digits=4, decimal_places=1, null=True, blank=True)
    occupation = models.CharField(max_length=160, blank=True)
    handedness = models.CharField(max_length=30, blank=True)
    notes = models.TextField(blank=True)
    opened_at = models.DateTimeField(null=True, blank=True)
    closed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at", "-pk"]
        indexes = [
            models.Index(fields=["patient", "-updated_at"]),
            models.Index(fields=["primary_clinician", "status"]),
        ]

    def __str__(self):
        return f"Evaluation case {self.pk} - {self.patient.full_name}"


class MedicalHistory(models.Model):
    """Structured, saveable history for an evaluation; fields may be incomplete."""

    evaluation_case = models.OneToOneField(
        EvaluationCase, on_delete=models.CASCADE, related_name="medical_history",
    )
    medical_conditions = models.JSONField(default=list, blank=True)
    neurological_history = models.TextField(blank=True)
    psychiatric_history = models.TextField(blank=True)
    vascular_risk_factors = models.JSONField(default=list, blank=True)
    stroke_tia_history = models.TextField(blank=True)
    head_injury_history = models.TextField(blank=True)
    sleep_concerns = models.TextField(blank=True)
    sensory_impairment = models.TextField(blank=True)
    substance_history = models.TextField(blank=True)
    current_medications = models.JSONField(default=list, blank=True)
    allergies = models.JSONField(default=list, blank=True)
    family_history = models.TextField(blank=True)
    updated_at = models.DateTimeField(auto_now=True)


class FunctionalAssessment(models.Model):
    """One functional domain observation; no automatic severity is inferred."""

    class Independence(models.TextChoices):
        INDEPENDENT = "independent", "Independent"
        SUPPORT = "support", "Needs support"
        DEPENDENT = "dependent", "Dependent"
        UNKNOWN = "unknown", "Not assessed"

    evaluation_case = models.ForeignKey(
        EvaluationCase, on_delete=models.CASCADE, related_name="functional_assessments",
    )
    domain = models.CharField(max_length=60)
    independence = models.CharField(max_length=20, choices=Independence.choices, default=Independence.UNKNOWN)
    changed_from_previous = models.BooleanField(null=True, blank=True)
    informant_source = models.CharField(max_length=120, blank=True)
    notes = models.TextField(blank=True)
    assessed_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["domain", "-assessed_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["evaluation_case", "domain"], name="unique_functional_domain_per_case"
            )
        ]


class CognitiveAssessment(models.Model):
    patient = models.ForeignKey("Patient", on_delete=models.PROTECT, related_name="cognitive_assessments")
    evaluation_case = models.ForeignKey(
        EvaluationCase, on_delete=models.SET_NULL, null=True, blank=True,
        related_name="cognitive_assessments",
    )
    assessment_name = models.CharField(max_length=120)
    assessment_date = models.DateField()
    administered_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT,
        related_name="administered_cognitive_assessments",
    )
    total_score = models.DecimalField(max_digits=7, decimal_places=2, null=True, blank=True)
    maximum_score = models.DecimalField(max_digits=7, decimal_places=2, null=True, blank=True)
    interpretation = models.TextField(blank=True)
    notes = models.TextField(blank=True)
    source = models.CharField(max_length=160, blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-assessment_date", "-created_at"]
        indexes = [models.Index(fields=["patient", "-assessment_date"])]


class ModelRun(models.Model):
    """Immutable provenance record for one model execution."""

    class Modality(models.TextChoices):
        MRI = "mri", "MRI"
        VOICE = "voice", "Voice"
        OTHER = "other", "Other"

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        PROCESSING = "processing", "Processing"
        COMPLETE = "complete", "Complete"
        FAILED = "failed", "Failed"

    class PatientReviewStatus(models.TextChoices):
        PENDING = "pending", "Awaiting clinician review"
        RELEASED = "released", "Released to patient"
        WITHHELD = "withheld", "Withheld from patient"

    evaluation_case = models.ForeignKey(
        EvaluationCase, on_delete=models.SET_NULL, null=True, blank=True, related_name="model_runs",
    )
    patient = models.ForeignKey(
        "Patient", on_delete=models.PROTECT, null=True, blank=True, related_name="model_runs",
    )
    clinical_snapshot = models.ForeignKey(
        "ClinicalFeatureSnapshot", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="model_runs",
    )
    source_dataset = models.CharField(max_length=80, blank=True)
    external_subject_id = models.CharField(max_length=100, blank=True)
    input_filename = models.CharField(max_length=255, blank=True)
    modality = models.CharField(max_length=20, choices=Modality.choices)
    model_name = models.CharField(max_length=120)
    model_version = models.CharField(max_length=120, blank=True)
    pipeline_version = models.CharField(max_length=120, blank=True)
    input_snapshot = models.JSONField(default=dict, blank=True)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED)
    quality_control = models.JSONField(default=dict, blank=True)
    output_payload = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True)
    worker_job_id = models.CharField(max_length=120, blank=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="created_model_runs",
    )
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    patient_review_status = models.CharField(
        max_length=20,
        choices=PatientReviewStatus.choices,
        default=PatientReviewStatus.PENDING,
    )
    patient_reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="patient_reviewed_model_runs",
    )
    patient_reviewed_at = models.DateTimeField(null=True, blank=True)
    patient_review_note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]
        indexes = [
            models.Index(fields=["patient", "modality", "-created_at"]),
            models.Index(fields=["status", "modality"]),
            models.Index(fields=["patient_review_status", "-created_at"]),
        ]

    @property
    def is_released_to_patient(self):
        return (
            self.status == self.Status.COMPLETE
            and self.patient_review_status == self.PatientReviewStatus.RELEASED
        )


class ClinicalReview(models.Model):
    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        FINAL = "final", "Final"

    evaluation_case = models.OneToOneField(
        EvaluationCase, on_delete=models.CASCADE, related_name="clinical_review",
    )
    reviewer = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="clinical_reviews",
    )
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.DRAFT)
    evidence_summary = models.TextField(blank=True)
    cognitive_functional_status = models.CharField(max_length=160, blank=True)
    cognitive_behavioral_syndrome = models.CharField(max_length=160, blank=True)
    provisional_etiology = models.CharField(max_length=160, blank=True)
    differential_considerations = models.TextField(blank=True)
    uncertainty = models.TextField(blank=True)
    recommendations = models.TextField(blank=True)
    follow_up_interval = models.CharField(max_length=120, blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    signed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)


class Report(models.Model):
    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        READY = "ready", "Ready for review"
        SIGNED = "signed", "Signed"
        SUPERSEDED = "superseded", "Superseded"

    patient = models.ForeignKey("Patient", on_delete=models.PROTECT, related_name="reports")
    evaluation_case = models.ForeignKey(
        EvaluationCase, on_delete=models.PROTECT, related_name="reports",
    )
    clinician = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="reports",
    )
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.DRAFT)
    report_type = models.CharField(max_length=80, default="Cognitive evaluation")
    version = models.PositiveIntegerField(default=1)
    clinical_summary = models.TextField(blank=True)
    findings = models.TextField(blank=True)
    interpretation = models.TextField(blank=True)
    limitations = models.TextField(blank=True)
    recommendations = models.TextField(blank=True)
    follow_up = models.TextField(blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    signed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at", "-version"]
        constraints = [
            models.UniqueConstraint(
                fields=["evaluation_case", "version"], name="unique_report_version_per_case"
            )
        ]

    def save(self, *args, **kwargs):
        if self.pk:
            previous = type(self).objects.get(pk=self.pk)
            mutable_fields = [
                field.attname for field in self._meta.concrete_fields
                if field.name not in {"id", "created_at"}
            ]
            changed = any(
                getattr(self, field_name) != getattr(previous, field_name)
                for field_name in mutable_fields
            )
            if previous.status == self.Status.SIGNED and changed:
                raise ValidationError("Signed reports are immutable; create a new version instead.")
        super().save(*args, **kwargs)


class ConsentRecord(models.Model):
    patient = models.ForeignKey("Patient", on_delete=models.PROTECT, related_name="consents")
    evaluation_case = models.ForeignKey(
        EvaluationCase, on_delete=models.SET_NULL, null=True, blank=True, related_name="consents",
    )
    consent_type = models.CharField(max_length=80)
    granted = models.BooleanField(default=False)
    consent_date = models.DateField()
    version = models.CharField(max_length=80, blank=True)
    recorded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="recorded_consents",
    )
    created_at = models.DateTimeField(auto_now_add=True)


class AuditEvent(models.Model):
    actor = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="audit_events",
    )
    event_type = models.CharField(max_length=80)
    object_type = models.CharField(max_length=80)
    object_id = models.CharField(max_length=80)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]
        indexes = [models.Index(fields=["object_type", "object_id", "-created_at"])]


class DoctorProfile(models.Model):
    """Scheduling and directory details for a clinician.

    Replaces the hardcoded ``AVAILABLE_DOCTORS`` list that used to live in
    ``core/views.py``. Because it hangs off a real ``User``, an appointment
    booked with a clinician is now reachable from that clinician's account -
    which the free-text ``Appointment.doctor_name`` never allowed.
    """

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
        related_name="doctor_profile",
    )
    display_name = models.CharField(
        max_length=120,
        help_text="Name shown to patients when booking, e.g. 'Dr Sharma'.",
    )
    specialty = models.CharField(max_length=120, blank=True)
    hospital = models.CharField(
        max_length=160, blank=True, help_text="Clinic or hospital the visit takes place at.",
    )
    phone = models.CharField(max_length=40, blank=True)
    photo = models.CharField(
        max_length=200, blank=True, help_text="Static path, e.g. 'core/images/doctors/dr-sharma.svg'.",
    )
    # 0 = Monday ... 6 = Sunday
    weekdays = models.JSONField(default=list, blank=True)
    # Values from Appointment.TimeWindow
    windows = models.JSONField(default=list, blank=True)
    accepting_patients = models.BooleanField(default=True)

    class Meta:
        ordering = ["display_name"]

    def __str__(self):
        return self.display_name

    def is_available_on(self, date_value, time_window):
        return (
            self.accepting_patients
            and date_value.weekday() in (self.weekdays or [])
            and time_window in (self.windows or [])
        )


class VoiceScreening(models.Model):
    """A persisted result from ``ml.voice.pipeline.predict_voice``.

    Until this model existed the pipeline's output was rendered once and then
    thrown away, so screening history, the reports view, and the risk
    distribution had nothing to read.  ``MRICase`` is the equivalent record on
    the imaging side; the two are deliberately separate because the models
    predict different things (this one is binary-with-abstain, MRI is a
    three-way severity assessment).
    """

    class Outcome(models.TextChoices):
        # These mirror the label strings ``predict_voice`` assigns, which are
        # what the UI has always displayed.
        UNLIKELY = "unlikely", "Alzheimer's Unlikely"
        LIKELY = "likely", "Alzheimer's Likely"
        # Not a third class from the model - it is the abstain path taken when
        # the sample is too weak to decide on (see VOICE_MIN_RELIABILITY_FOR_DECISION).
        INCONCLUSIVE = "inconclusive", "Inconclusive"

    class Source(models.TextChoices):
        QUESTIONNAIRE = "questionnaire", "Screening questionnaire"
        VOICE_TEST = "voice_test", "Voice model test"

    # Nullable because both screening views are reachable while signed out.
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
        related_name="voice_screenings", null=True, blank=True,
        help_text="Who ran the screening. Null for anonymous sessions.",
    )
    patient = models.ForeignKey(
        "Patient", on_delete=models.CASCADE,
        related_name="voice_screenings", null=True, blank=True,
        help_text="The clinical record this result belongs to, when run by a clinician.",
    )
    evaluation_case = models.ForeignKey(
        "EvaluationCase", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="voice_screenings",
    )
    model_run = models.OneToOneField(
        "ModelRun", on_delete=models.SET_NULL, null=True, blank=True,
        related_name="voice_screening",
    )
    source = models.CharField(max_length=20, choices=Source.choices, default=Source.VOICE_TEST)
    created_at = models.DateTimeField(auto_now_add=True)

    outcome = models.CharField(max_length=20, choices=Outcome.choices)
    probability = models.FloatField(help_text="Ensemble probability as a percentage, 0-100.")
    decision_threshold = models.FloatField(
        help_text="Threshold the probability was compared against, as a percentage.",
    )

    # Quality signals - the UI grades results on these, and an inconclusive
    # outcome is only interpretable alongside them.
    reliability_score = models.FloatField(default=0.0)
    feature_coverage = models.FloatField(default=0.0, help_text="Percentage, 0-100.")
    outlier_rate = models.FloatField(default=0.0)

    # Inputs the clinician supplied, kept so a result stays interpretable even
    # if the patient record is edited afterwards.
    age = models.PositiveIntegerField(null=True, blank=True)
    sex = models.CharField(max_length=20, blank=True)
    mmse = models.FloatField(null=True, blank=True)

    transcript_source = models.CharField(max_length=40, blank=True)
    transcript_word_count = models.PositiveIntegerField(default=0)
    transcript_confidence = models.FloatField(default=0.0, help_text="Percentage, 0-100.")

    model_source = models.CharField(max_length=100, blank=True)
    warnings = models.JSONField(default=list, blank=True)
    provider_scores = models.JSONField(default=dict, blank=True)
    diagnostics = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at", "-pk"]
        indexes = [
            models.Index(fields=["user", "-created_at"]),
            models.Index(fields=["patient", "-created_at"]),
        ]

    def __str__(self):
        return f"VoiceScreening {self.get_outcome_display()} ({self.probability:.1f}%)"

    @property
    def is_conclusive(self):
        return self.outcome != self.Outcome.INCONCLUSIVE

    @classmethod
    def outcome_from_label(cls, label):
        """Map a ``predict_voice`` label string onto an ``Outcome`` value."""
        return {
            "Alzheimer's Likely": cls.Outcome.LIKELY,
            "Alzheimer's Unlikely": cls.Outcome.UNLIKELY,
            "Inconclusive": cls.Outcome.INCONCLUSIVE,
        }.get(label, cls.Outcome.INCONCLUSIVE)

    @classmethod
    def record(
        cls, result, *, user=None, patient=None, evaluation_case=None,
        model_run=None, source=Source.VOICE_TEST, metadata=None,
    ):
        """Persist a ``predict_voice`` result. Returns None for anonymous runs.

        Invalid payloads and database failures propagate so callers cannot
        present an assessment that was not added to the clinical record.
        """
        if user is None or not getattr(user, "is_authenticated", False):
            return None

        metadata = metadata or {}
        reliability = result.get("reliability") or {}
        return cls.objects.create(
            user=user,
            patient=patient,
            evaluation_case=evaluation_case,
            model_run=model_run,
            source=source,
            outcome=cls.outcome_from_label(result.get("label")),
            probability=float(result.get("probability") or 0.0),
            decision_threshold=float(result.get("decision_threshold") or 0.0),
            reliability_score=float(reliability.get("score") or 0.0),
            feature_coverage=float(result.get("feature_coverage") or 0.0),
            outlier_rate=float(reliability.get("outlier_rate") or 0.0),
            age=metadata.get("age") or None,
            sex=str(metadata.get("sex") or "")[:20],
            mmse=metadata.get("mmse"),
            transcript_source=str(result.get("transcript_source") or "")[:40],
            transcript_word_count=int(result.get("transcript_word_count") or 0),
            transcript_confidence=float(result.get("transcript_confidence") or 0.0),
            model_source=str(result.get("model_source") or "")[:100],
            warnings=list(result.get("warnings") or []),
            provider_scores=result.get("provider_scores") or {},
            diagnostics=result.get("diagnostics") or {},
        )


class VoiceBiomarkerAssessment(models.Model):
    """Descriptive measurements only; raw audio and transcript are not retained."""

    patient = models.ForeignKey("Patient", on_delete=models.PROTECT, related_name="voice_biomarker_assessments")
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="voice_biomarker_assessments",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    task_reference = models.CharField(max_length=80)
    language = models.CharField(max_length=10, choices=[("en", "English"), ("ne", "Nepali")])
    method_version = models.CharField(max_length=30, default="energy-descriptive-v1")
    measurements = models.JSONField(default=dict)
    quality_flags = models.JSONField(default=list)
    comparison_conditions_confirmed = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at", "-pk"]


class InferenceJob(models.Model):
    """Durable work record for bounded, retryable model execution."""

    class JobType(models.TextChoices):
        MRI = "mri", "MRI inference"

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    job_type = models.CharField(max_length=20, choices=JobType.choices)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED)
    mri_case = models.OneToOneField(
        MRICase,
        on_delete=models.CASCADE,
        related_name="inference_job",
        null=True,
        blank=True,
    )
    attempts = models.PositiveSmallIntegerField(default=0)
    max_attempts = models.PositiveSmallIntegerField(default=3)
    available_at = models.DateTimeField(default=timezone.now)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    error_code = models.CharField(max_length=60, blank=True)
    error_message = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["created_at"]
        indexes = [models.Index(fields=["status", "available_at"])]

    def __str__(self):
        return f"{self.get_job_type_display()} {self.pk} ({self.get_status_display()})"
