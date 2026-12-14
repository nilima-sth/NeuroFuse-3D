from django import forms

from .forms import apply_shared_styles
from .services.voice_biomarkers import measure_upload


class VoiceBiomarkerForm(forms.Form):
    recording = forms.FileField(label="Single-speaker recording", widget=forms.ClearableFileInput(attrs={"accept": ".wav"}))
    task_reference = forms.CharField(
        max_length=80, initial="picture-description-1", label="Task / prompt reference",
        help_text="Use the same reference only when the exact same task and prompt are repeated.",
    )
    language = forms.ChoiceField(choices=[("en", "English"), ("ne", "Nepali")])
    transcript = forms.CharField(
        required=False, max_length=20000, widget=forms.Textarea(attrs={"rows": 4}),
        label="Optional participant-only English transcript",
        help_text="Manually transcribe the complete recording. Text is used for a word-count estimate and then discarded.",
    )
    single_speaker_confirmed = forms.BooleanField(label="The recording contains only the patient's voice.")
    consent_confirmed = forms.BooleanField(label="I confirm consent to process this recording and save its measurements.")
    comparison_conditions_confirmed = forms.BooleanField(
        required=False, label="For comparison: same prompt, microphone, placement and recording conditions as the previous sample.",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_shared_styles(self)

    def clean(self):
        cleaned = super().clean()
        if cleaned.get("transcript") and cleaned.get("language") != "en":
            self.add_error("transcript", "Word-count estimation currently accepts an English transcript only.")
        if not self.errors and cleaned.get("recording"):
            try:
                self.measurements, self.quality_flags = measure_upload(cleaned["recording"], cleaned.get("transcript", ""))
            except forms.ValidationError as exc:
                self.add_error("recording", exc)
        return cleaned
