import json
from pathlib import Path

from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User
from django.utils import timezone

from .models import (
    Appointment,
    CareProfile,
    ClinicalFeatureSnapshot,
    ClinicalReview,
    CognitiveAssessment,
    DoctorVisit,
    EvaluationCase,
    HealthNote,
    MRICase,
    Patient,
    Report,
    Reminder,
    UserProfile,
    WellnessEntry,
)
from .services.access import is_approved_doctor, patients_for_doctor
from .services.model_inputs import encode_sex_for_mri
from .validators import nifti_spatial_shape, validate_mri_upload, validate_voice_upload

BASE_INPUT_CLASS = "nf-control"
TEXTAREA_CLASS = "nf-control nf-control--textarea"
CHECKBOX_CLASS = "nf-checkbox"
BOOLEAN_CHOICES = [(0, "No"), (1, "Yes")]
GENDER_CODE_CHOICES = [(0, "Male"), (1, "Female")]
ETHNICITY_CODE_CHOICES = [
    (0, "Caucasian"),
    (1, "African American"),
    (2, "Asian"),
    (3, "Other"),
]
EDUCATION_CODE_CHOICES = [
    (0, "None"),
    (1, "High School"),
    (2, "Bachelor's"),
    (3, "Higher"),
]


class DateInput(forms.DateInput):
    input_type = "date"


class TimeInput(forms.TimeInput):
    input_type = "time"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("format", "%H:%M")
        super().__init__(*args, **kwargs)


class DateTimeLocalInput(forms.DateTimeInput):
    input_type = "datetime-local"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("format", "%Y-%m-%dT%H:%M")
        super().__init__(*args, **kwargs)


def apply_shared_styles(form):
    for name, field in form.fields.items():
        if isinstance(field.widget, forms.CheckboxInput):
            field.widget.attrs["class"] = CHECKBOX_CLASS
            continue
        if isinstance(field.widget, forms.Textarea):
            field.widget.attrs["class"] = TEXTAREA_CLASS
        elif isinstance(field.widget, forms.Select):
            field.widget.attrs["class"] = "nf-control nf-control--select"
        else:
            field.widget.attrs["class"] = BASE_INPUT_CLASS
        if name not in {"notes", "details", "doctor_advice", "advice", "findings_summary"}:
            field.widget.attrs.setdefault("autocomplete", "off")


class AppointmentForm(forms.ModelForm):
    appointment_time = forms.TimeField(
        required=False,
        input_formats=["%H:%M"],
        widget=TimeInput(),
    )

    class Meta:
        model = Appointment
        fields = [
            "patient_name",
            "email",
            "appointment_date",
            "appointment_time",
            "time_window",
            "notes",
        ]
        widgets = {
            "appointment_date": DateInput(),
            "notes": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["appointment_date"].widget.attrs["min"] = timezone.localdate().isoformat()
        apply_shared_styles(self)

    def clean_appointment_date(self):
        value = self.cleaned_data["appointment_date"]
        if value < timezone.localdate():
            raise forms.ValidationError("Choose today or a future date.")
        return value


class AppointmentRequestStepOneForm(forms.Form):
    patient_name = forms.CharField(max_length=120)
    email = forms.EmailField()
    appointment_date = forms.DateField(widget=DateInput())
    time_window = forms.ChoiceField(choices=Appointment.TimeWindow.choices)
    notes = forms.CharField(required=False, widget=forms.Textarea(attrs={"rows": 4}))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["appointment_date"].widget.attrs["min"] = timezone.localdate().isoformat()
        apply_shared_styles(self)

    def clean_appointment_date(self):
        value = self.cleaned_data["appointment_date"]
        if value < timezone.localdate():
            raise forms.ValidationError("Choose today or a future date.")
        return value

# Shown in addition to PRIVATE_SIDEBAR_ITEMS, for clinicians only. Hiding the

class AppointmentDoctorChoiceForm(forms.Form):
    doctor_name = forms.ChoiceField(widget=forms.RadioSelect)

    def __init__(self, *args, doctor_choices=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["doctor_name"].choices = doctor_choices or []


class AppointmentStatusForm(forms.ModelForm):
    class Meta:
        model = Appointment
        fields = ["status"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


class WellnessEntryForm(forms.ModelForm):
    class Meta:
        model = WellnessEntry
        fields = [
            "entry_date",
            "mood",
            "sleep_hours",
            "hydration_glasses",
            "walk_minutes",
            "wellness_score",
            "notes",
        ]
        widgets = {
            "entry_date": DateInput(),
            "notes": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


class QuestionnaireScreeningForm(forms.Form):
    patient = forms.ModelChoiceField(queryset=Patient.objects.none(), required=False)
    age = forms.IntegerField(min_value=50, max_value=79)
    gender = forms.ChoiceField(choices=GENDER_CODE_CHOICES)
    mmse = forms.FloatField(min_value=0.0, max_value=30.0)
    voice_sample = forms.FileField(help_text="Use the microphone recorder below to capture a WAV voice sample.")
    transcript = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={"rows": 4}),
        help_text="Use at least 21 words unless an approved transcription service is configured.",
    )

    numeric_field_config = {
        "age": {"min": 50, "max": 79, "step": 1, "placeholder": "Enter age"},
        "mmse": {"min": 0.0, "max": 30.0, "step": 0.1, "placeholder": "Enter MMSE"},
    }

    def __init__(self, *args, user=None, **kwargs):
        super().__init__(*args, **kwargs)
        if is_approved_doctor(user):
            self.fields["patient"].queryset = patients_for_doctor(user)
            self.fields["patient"].required = True
            self.fields["patient"].empty_label = "Select the patient being assessed"
        else:
            self.fields.pop("patient")
        apply_shared_styles(self)
        
        required_fields = {"age", "gender", "mmse", "voice_sample"}
        for name, field in self.fields.items():
            if name in required_fields:
                field.required = True
            else:
                field.required = False
                
        labels = {
            "age": "Age",
            "gender": "Gender",
            "mmse": "MMSE",
            "voice_sample": "Voice recording",
            "transcript": "Transcript",
        }
        for name, label in labels.items():
            self.fields[name].label = label

        help_texts = {
            "gender": "Dataset mapping: 0 = Male, 1 = Female.",
            "voice_sample": "Record or upload a clear PCM WAV sample. Use at least 29 seconds; 30 to 45 seconds works best.",
            "transcript": "Optional, but recommended for strongest voice-model stability because language features are extracted from it.",
        }
        for name, text in help_texts.items():
            if name in self.fields:
                self.fields[name].help_text = text

        for name, config in self.numeric_field_config.items():
            field = self.fields[name]
            field.help_text = f"Keep it between {config['min']} and {config['max']}."
            field.widget = forms.NumberInput(
                attrs={
                    "class": BASE_INPUT_CLASS,
                    "min": config["min"],
                    "max": config["max"],
                    "step": config["step"],
                    "placeholder": config["placeholder"],
                }
            )
        self.fields["voice_sample"].widget.attrs["accept"] = ".wav,audio/wav"

    def clean_voice_sample(self):
        return validate_voice_upload(self.cleaned_data["voice_sample"])


class VoiceOnlyTestForm(forms.Form):
    patient = forms.ModelChoiceField(queryset=Patient.objects.none(), required=False)
    patient_demo_voice = forms.BooleanField(required=False, widget=forms.HiddenInput)
    demo_voice_sample = forms.ChoiceField(label="Demo recording", required=False)
    # Scores a stored ADReSS evaluation row instead of extracting features from
    # audio. The published extractor was never released, so the live path cannot
    # reproduce the training feature scale; see ml/voice/cohort.py.
    cohort_case = forms.ChoiceField(label="Evaluation case", required=False)
    age = forms.IntegerField(min_value=50, max_value=120, required=False)
    gender = forms.ChoiceField(choices=GENDER_CODE_CHOICES, required=False)
    mmse = forms.FloatField(min_value=0.0, max_value=30.0, required=False)
    voice_sample = forms.FileField(required=False, help_text="Use a WAV recording instead of recording with this device.")
    transcript = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={"rows": 4}),
        help_text="If a transcript is available, you can review or edit it here.",
    )

    def __init__(self, *args, user=None, **kwargs):
        super().__init__(*args, **kwargs)
        if is_approved_doctor(user):
            self.fields["patient"].queryset = patients_for_doctor(user)
            self.fields["patient"].required = True
            self.fields["patient"].empty_label = "Select the patient being assessed"
        else:
            self.fields.pop("patient")
        apply_shared_styles(self)
        self.fields["age"].label = "Age"
        self.fields["gender"].label = "Gender"
        self.fields["mmse"].label = "MMSE"
        self.fields["voice_sample"].label = "Voice recording"
        self.fields["transcript"].label = "Transcript"
        self.fields["voice_sample"].widget.attrs["accept"] = ".wav,audio/wav"
        manifest_path = Path(__file__).resolve().parents[2] / "docs" / "voice-demo-manifest.json"
        choices = [("", "Choose a supplied ADReSS demo recording")]
        if manifest_path.is_file():
            try:
                choices.extend((item["subject"], item["subject"]) for item in json.loads(manifest_path.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError):
                pass
        self.fields["demo_voice_sample"].choices = choices
        try:
            from ml.voice.cohort import list_cohort_cases

            self.fields["cohort_case"].choices = [("", "Choose an evaluation case")] + [
                (
                    case["case_id"],
                    "Case {id} - age {age}, {sex}".format(
                        id=case["case_id"],
                        age=case["age"] if case["age"] is not None else "n/a",
                        sex=case["sex"],
                    ),
                )
                for case in list_cohort_cases()
            ]
        except Exception:
            # The provider CSVs are optional at runtime; without them the
            # cohort picker simply stays empty rather than breaking the page.
            self.fields["cohort_case"].choices = [("", "Evaluation cohort unavailable")]
        patient = self.initial.get("patient") or (self.data.get("patient") if self.is_bound else None)
        if patient:
            try:
                patient_id = getattr(patient, "pk", patient)
                snapshot = ClinicalFeatureSnapshot.objects.filter(patient_id=patient_id).first()
                if snapshot:
                    values = snapshot.values
                    self.initial.setdefault("age", values.get("age_at_visit"))
                    self.initial.setdefault("gender", 0 if values.get("sex") == Patient.Sex.MALE else 1 if values.get("sex") == Patient.Sex.FEMALE else None)
                    self.initial.setdefault("mmse", values.get("MMSE"))
            except (TypeError, ValueError):
                pass

        self.fields["age"].widget = forms.NumberInput(
            attrs={
                "class": BASE_INPUT_CLASS,
                "min": 50,
                "max": 79,
                "step": 1,
                "placeholder": "Enter age (50-79)",
            }
        )
        self.fields["mmse"].widget = forms.NumberInput(
            attrs={
                "class": BASE_INPUT_CLASS,
                "min": 0,
                "max": 30,
                "step": 0.1,
                "placeholder": "Enter MMSE (required)",
            }
        )

    def clean_voice_sample(self):
        upload = self.cleaned_data.get("voice_sample")
        return validate_voice_upload(upload) if upload else None

    def clean(self):
        cleaned = super().clean()
        if (
            not cleaned.get("voice_sample")
            and not cleaned.get("demo_voice_sample")
            and not cleaned.get("patient_demo_voice")
            and not cleaned.get("cohort_case")
        ):
            self.add_error(
                "voice_sample",
                "Select an evaluation case, record a sample, upload a WAV file, or choose a demo recording.",
            )
        return cleaned


class ReminderForm(forms.ModelForm):
    reminder_at = forms.DateTimeField(
        input_formats=["%Y-%m-%dT%H:%M"],
        widget=DateTimeLocalInput(),
    )

    class Meta:
        model = Reminder
        fields = ["reminder_type", "title", "reminder_at", "recurrence", "notes"]
        widgets = {
            "notes": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)

    def clean_reminder_at(self):
        value = self.cleaned_data["reminder_at"]
        if value <= timezone.now():
            raise forms.ValidationError("Choose a future reminder time.")
        return value


class CareProfileForm(forms.ModelForm):
    next_checkup = forms.DateTimeField(
        required=False,
        input_formats=["%Y-%m-%dT%H:%M"],
        widget=DateTimeLocalInput(),
    )

    class Meta:
        model = CareProfile
        fields = [
            "patient_name",
            "caregiver_name",
            "caregiver_contact",
            "family_contact_name",
            "family_contact",
            "doctor_name",
            "doctor_contact",
            "next_checkup",
            "doctor_advice",
            "home_address",
            "clinic_address",
            "hospital_address",
            "alert_threshold",
        ]
        widgets = {
            "doctor_advice": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


class DoctorVisitForm(forms.ModelForm):
    next_checkup = forms.DateTimeField(
        required=False,
        input_formats=["%Y-%m-%dT%H:%M"],
        widget=DateTimeLocalInput(),
    )

    class Meta:
        model = DoctorVisit
        fields = [
            "visit_date",
            "visited",
            "doctor_name",
            "advice",
            "next_checkup",
            "notes",
        ]
        widgets = {
            "visit_date": DateInput(),
            "advice": forms.Textarea(attrs={"rows": 3}),
            "notes": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


class HealthNoteForm(forms.ModelForm):
    class Meta:
        model = HealthNote
        fields = ["note_type", "title", "details"]
        widgets = {
            "details": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


YES_NO_CHOICES = [("", "Unknown / prefer not to say"), (1, "Yes"), (0, "No")]

# Field names must match ml.mri.preprocessing.clinical_features.CLINICAL_FIELDS
# exactly -- that module raises KeyError on any unrecognized key.
MRI_CLINICAL_FLOAT_FIELDS = [
    "apoe", "age_at_visit", "education_years", "MMSE", "ANIMALS", "tma", "tmb",
    "srtfree", "srttotal", "VEG", "digsym", "asscmem", "mentcont", "DEP",
]


class MRICaseForm(forms.ModelForm):
    PIPELINE_LEGACY = "legacy"
    PIPELINE_RESEARCH_128 = "research_128"
    PIPELINE_FUSION = "fusion_model"

    inference_pipeline = forms.CharField(
        initial=PIPELINE_LEGACY,
        required=False,
        widget=forms.HiddenInput,
    )
    demo_fixture = forms.ChoiceField(required=False, label="Local 3D demo fixture")
    patient_demo_fixture = forms.BooleanField(required=False, widget=forms.HiddenInput)
    patient = forms.ModelChoiceField(queryset=Patient.objects.none(), required=False)
    sex = forms.ChoiceField(
        required=False,
        choices=[(Patient.Sex.UNKNOWN, "Unknown / not recorded"), *[
            choice for choice in Patient.Sex.choices if choice[0] != Patient.Sex.UNKNOWN
        ]],
        label="Sex recorded in patient record",
    )
    daddem = forms.ChoiceField(required=False, choices=[*YES_NO_CHOICES, ("5", "Unknown / N/A (source code 5)"), ("9", "Unknown / N/A (source code 9)")], label="Father had dementia?")
    momdem = forms.ChoiceField(required=False, choices=[*YES_NO_CHOICES, ("5", "Unknown / N/A (source code 5)"), ("9", "Unknown / N/A (source code 9)")], label="Mother had dementia?")
    apoe = forms.FloatField(required=False, label="APOE genotype code", help_text="Raw 2-digit allele-pair code (e.g. 33), if known.")
    age_at_visit = forms.FloatField(required=False)
    education_years = forms.FloatField(required=False)
    MMSE = forms.FloatField(required=False, label="MMSE score", min_value=0, max_value=30)
    ANIMALS = forms.FloatField(required=False, label="Animal fluency count")
    tma = forms.FloatField(required=False, label="Trail Making Test A")
    tmb = forms.FloatField(required=False, label="Trail Making Test B")
    srtfree = forms.FloatField(required=False, label="Selective Reminding Test (free recall)")
    srttotal = forms.FloatField(required=False, label="Selective Reminding Test (total)")
    VEG = forms.FloatField(required=False, label="Verbal fluency (vegetables)")
    digsym = forms.FloatField(required=False, label="Digit Symbol score")
    asscmem = forms.FloatField(required=False, label="Associate memory score")
    mentcont = forms.FloatField(required=False, label="Mental control score")
    DEP = forms.FloatField(required=False, label="Depression score")

    class Meta:
        model = MRICase
        fields = ["patient", "scan_reference", "scan_file", "findings_summary"]
        widgets = {
            "findings_summary": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, user=None, **kwargs):
        super().__init__(*args, **kwargs)
        from django.conf import settings
        self.fusion_model_enabled = getattr(settings, "MRI_FUSION_ENABLED", False)
        if getattr(settings, "MRI_RESEARCH_128_ENABLED", False):
            self.fields["inference_pipeline"].initial = self.PIPELINE_RESEARCH_128
        if self.fusion_model_enabled:
            self.fields["inference_pipeline"].initial = self.PIPELINE_FUSION
        if is_approved_doctor(user):
            self.fields["patient"].queryset = patients_for_doctor(user)
            self.fields["patient"].required = True
            self.fields["patient"].empty_label = "Select the patient being assessed"
        else:
            self.fields.pop("patient")
        self.fields["findings_summary"].required = False
        self.fields["scan_file"].widget.attrs["accept"] = ".nii,.nii.gz"
        if getattr(settings, "MRI_DEMO_ENABLED", False):
            fixtures = sorted(p.name for p in settings.MRI_DEMO_FIXTURE_DIR.glob("*.nii.gz"))
            self.fields["demo_fixture"].choices = [("", "Use an uploaded 3D scan")] + [
                (name, name) for name in fixtures[:12]
            ]
            self.fields["demo_fixture"].label = "Demo scan (optional)"
            self.fields["demo_fixture"].help_text = "Choose a matching demo scan when one is available."
        else:
            self.fields.pop("demo_fixture")
            self.fields.pop("patient_demo_fixture")
        if "demo_fixture" in self.fields:
            self.fields["scan_file"].required = False
        apply_shared_styles(self)

    def clean_scan_file(self):
        # demo_fixture/patient_demo_fixture are declared after scan_file, so
        # they are not in cleaned_data yet when this runs -- the "file is
        # required unless a demo scan was chosen" rule lives in clean()
        # below, which runs once every field has been cleaned.
        upload = self.cleaned_data.get("scan_file")
        return validate_mri_upload(upload) if upload else None

    def clean(self):
        cleaned = super().clean()
        if cleaned.get("scan_file"):
            cleaned["demo_fixture"] = ""
            cleaned["patient_demo_fixture"] = False
        if not cleaned.get("scan_file") and not cleaned.get("demo_fixture") and not cleaned.get("patient_demo_fixture"):
            self.add_error("scan_file", "Upload a non-empty NIfTI MRI file, or choose a demo scan.")
        # New Fusion Model cases always use the selected complete pipeline;
        # preparation/provenance is checked in the worker, never inferred from shape.
        from django.conf import settings
        if self.fusion_model_enabled:
            cleaned["inference_pipeline"] = self.PIPELINE_FUSION
            return cleaned
        upload = cleaned.get("scan_file")
        use_research = (
            upload is not None
            and getattr(settings, "MRI_RESEARCH_128_ENABLED", False)
            and nifti_spatial_shape(upload) == (128, 128, 128)
        )
        cleaned["inference_pipeline"] = (
            self.PIPELINE_RESEARCH_128 if use_research else self.PIPELINE_LEGACY
        )
        return cleaned

    def save(self, commit=True):
        if not self.instance.pk:
            self.instance.scan_date = timezone.localdate()
        return super().save(commit=commit)

    def clinical_data(self) -> dict:
        """Build the clinical dict for ml.mri.inference.predict(), omitting
        any field the user left blank (never coercing blank to 0 -- 0 is a
        real, different value for several of these fields)."""
        data = {}
        patient = self.cleaned_data.get("patient")
        if patient:
            snapshot = ClinicalFeatureSnapshot.objects.filter(patient=patient).first()
            if snapshot:
                data.update({key: value for key, value in snapshot.values.items() if key != "sex" and value is not None})
                try:
                    snapshot_sex = encode_sex_for_mri(snapshot.values.get("sex"))
                except ValueError:
                    # A stored value that isn't in canonical male/female/unknown
                    # form (legacy data) shouldn't 500 the whole request --
                    # just treat sex as not on file for this run.
                    snapshot_sex = None
                if snapshot_sex is not None:
                    data["sex"] = snapshot_sex
        for field in ["daddem", "momdem", *MRI_CLINICAL_FLOAT_FIELDS]:
            if self.add_prefix(field) in self.data:
                data.pop(field, None)
            value = self.cleaned_data.get(field)
            if value not in (None, ""):
                data[field] = float(value)
        if self.add_prefix("sex") in self.data:
            data.pop("sex", None)
        if self.cleaned_data.get("sex"):
            encoded_sex = encode_sex_for_mri(self.cleaned_data["sex"])
            if encoded_sex is not None:
                data["sex"] = encoded_sex
        return data


# --- Authentication -------------------------------------------------------

NEUROFUSE_INPUT_STYLE = (
    "width:100%; padding:10px 12px 10px 34px; border:1px solid #E5E7EB;"
    " border-radius:6px; font-size:13px; color:#1F2937; background:#F9FAFB; outline:none;"
)


class EmailLoginForm(AuthenticationForm):
    """Sign in with an email address.

    Only relabels the stock ``username`` field - the actual email lookup happens
    in ``core.auth_backends.EmailBackend``.
    """

    username = forms.EmailField(
        label="Email address",
        widget=forms.EmailInput(attrs={
            "placeholder": "you@example.com",
            "autocomplete": "email",
            "autofocus": True,
            "style": NEUROFUSE_INPUT_STYLE,
        }),
    )
    password = forms.CharField(
        label="Password",
        strip=False,
        widget=forms.PasswordInput(attrs={
            "placeholder": "••••••••",
            "autocomplete": "current-password",
            "style": NEUROFUSE_INPUT_STYLE,
        }),
    )

    error_messages = {
        **AuthenticationForm.error_messages,
        "invalid_login": "That email and password do not match an account.",
    }


class PatientSignupForm(UserCreationForm):
    """Public registration. Always creates a PATIENT account.

    There is deliberately no role field: allowing a visitor to declare
    themselves a clinician would hand out access to patient records. Doctor
    accounts are created by an administrator in /admin/ instead.
    """

    full_name = forms.CharField(
        max_length=150,
        label="Full name",
        widget=forms.TextInput(attrs={
            "placeholder": "Your full name",
            "autocomplete": "name",
            "style": NEUROFUSE_INPUT_STYLE,
        }),
    )
    email = forms.EmailField(
        label="Email address",
        widget=forms.EmailInput(attrs={
            "placeholder": "you@example.com",
            "autocomplete": "email",
            "style": NEUROFUSE_INPUT_STYLE,
        }),
    )

    class Meta:
        model = User
        fields = ("full_name", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["password1"].widget.attrs.update({
            "placeholder": "Min. 8 characters",
            "autocomplete": "new-password",
            "style": NEUROFUSE_INPUT_STYLE,
        })
        self.fields["password2"].widget.attrs.update({
            "placeholder": "Re-enter password",
            "autocomplete": "new-password",
            "style": NEUROFUSE_INPUT_STYLE,
        })
        self.fields["password1"].label = "Password"
        self.fields["password2"].label = "Confirm password"
        # Username is derived from the email; drop it from the visible form.
        self.fields.pop("username", None)

    def clean_email(self):
        email = self.cleaned_data["email"].strip()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        if User.objects.filter(username__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        return email

    def save(self, commit=True):
        user = super().save(commit=False)
        email = self.cleaned_data["email"]
        full_name = self.cleaned_data["full_name"].strip()

        # The stock User model still requires a username; use the email so it
        # stays unique and stable.
        user.username = email
        user.email = email
        parts = full_name.split(" ", 1)
        user.first_name = parts[0][:150]
        user.last_name = (parts[1] if len(parts) > 1 else "")[:150]

        if commit:
            user.save()
            UserProfile.objects.update_or_create(
                user=user,
                defaults={
                    "role": UserProfile.Role.PATIENT,
                    "full_name": full_name,
                },
            )
        return user


class PatientRecordForm(forms.ModelForm):
    """Used by clinicians to create and edit their own patient records.

    ``doctor`` is deliberately absent - assignment is set by the view from the
    signed-in clinician, never from posted data.
    """

    class Meta:
        model = Patient
        fields = [
            "full_name",
            "email",
            "phone",
            "date_of_birth",
            "sex",
            "stage",
            "last_visit",
            "notes",
        ]
        widgets = {
            "date_of_birth": DateInput(),
            "last_visit": DateInput(),
            "notes": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["sex"].required = False
        if not self.instance.pk:
            self.fields["stage"].required = False
            self.fields["stage"].widget = forms.HiddenInput()
        apply_shared_styles(self)

    def clean_stage(self):
        if not self.instance.pk:
            return Patient.Stage.PENDING
        return self.cleaned_data.get("stage") or self.instance.stage

    def clean_date_of_birth(self):
        value = self.cleaned_data.get("date_of_birth")
        if value and value > timezone.localdate():
            raise forms.ValidationError("Date of birth cannot be in the future.")
        return value

    def clean_last_visit(self):
        value = self.cleaned_data.get("last_visit")
        if value and value > timezone.localdate():
            raise forms.ValidationError("Last visit cannot be in the future.")
        return value


class ReportForm(forms.ModelForm):
    class Meta:
        model = Report
        fields = [
            "evaluation_case", "report_type", "clinical_summary", "findings",
            "interpretation", "limitations", "recommendations", "follow_up",
        ]
        widgets = {
            "clinical_summary": forms.Textarea(attrs={"rows": 4}),
            "findings": forms.Textarea(attrs={"rows": 5}),
            "interpretation": forms.Textarea(attrs={"rows": 5}),
            "limitations": forms.Textarea(attrs={"rows": 3}),
            "recommendations": forms.Textarea(attrs={"rows": 4}),
            "follow_up": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, user=None, patient=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["evaluation_case"].queryset = EvaluationCase.objects.filter(
            primary_clinician=user,
            patient=patient,
        )
        apply_shared_styles(self)


class MRIReviewReportForm(forms.ModelForm):
    """Clinician-authored interpretation attached to one fixed MRI evaluation."""

    class Meta:
        model = Report
        fields = [
            "report_type", "clinical_summary", "findings", "interpretation",
            "limitations", "recommendations", "follow_up",
        ]
        labels = {
            "report_type": "Report title",
            "clinical_summary": "Relevant clinical context",
            "findings": "MRI findings reviewed by clinician",
            "interpretation": "Clinician interpretation",
            "limitations": "Limitations and uncertainty",
            "recommendations": "Recommendations",
            "follow_up": "Follow-up plan",
        }
        widgets = {
            "clinical_summary": forms.Textarea(attrs={"rows": 3}),
            "findings": forms.Textarea(attrs={"rows": 4}),
            "interpretation": forms.Textarea(attrs={"rows": 4}),
            "limitations": forms.Textarea(attrs={"rows": 3}),
            "recommendations": forms.Textarea(attrs={"rows": 3}),
            "follow_up": forms.Textarea(attrs={"rows": 2}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["interpretation"].help_text = (
            "Required before the report can be signed and the AI result can be released."
        )
        apply_shared_styles(self)


class CognitiveAssessmentForm(forms.ModelForm):
    class Meta:
        model = CognitiveAssessment
        fields = [
            "assessment_name", "assessment_date", "total_score", "maximum_score",
            "interpretation", "notes", "source",
        ]
        widgets = {
            "assessment_date": DateInput(),
            "interpretation": forms.Textarea(attrs={"rows": 3}),
            "notes": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)


class ClinicalReviewForm(forms.ModelForm):
    class Meta:
        model = ClinicalReview
        fields = [
            "evidence_summary", "cognitive_functional_status",
            "cognitive_behavioral_syndrome", "provisional_etiology",
            "differential_considerations", "uncertainty", "recommendations",
            "follow_up_interval",
        ]
        widgets = {
            "evidence_summary": forms.Textarea(attrs={"rows": 4}),
            "differential_considerations": forms.Textarea(attrs={"rows": 3}),
            "uncertainty": forms.Textarea(attrs={"rows": 3}),
            "recommendations": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)
