from django import forms

from .forms import apply_shared_styles
from .services.voice_biomarkers import measure_upload


class VoiceBiomarkerForm(forms.Form):
    recording = forms.FileField(label="Single-speaker recording", widget=forms.ClearableFileInput(attrs={"accept": ".wav"}))
    demo_recording = forms.BooleanField(
        required=False, label="This is the synthetic demo recording for testing, not a patient's voice."
    )
    picture_confirmed = forms.BooleanField(
        label="I confirm this recording describes the Cookie Jar picture shown above."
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

    def __init__(self, *args, allow_demo=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_demo = allow_demo
        if allow_demo:
            for name in ("picture_confirmed", "single_speaker_confirmed", "consent_confirmed"):
                self.fields[name].required = False
        else:
            self.fields.pop("demo_recording")
        apply_shared_styles(self)

    def clean(self):
        cleaned = super().clean()
        is_demo = self.allow_demo and cleaned.get("demo_recording", False)
        if is_demo:
            if cleaned.get("transcript"):
                self.add_error("transcript", "Leave the transcript empty for synthetic demo sound.")
            cleaned["comparison_conditions_confirmed"] = False
        else:
            for name in ("picture_confirmed", "single_speaker_confirmed", "consent_confirmed"):
                if not cleaned.get(name) and name in self.fields and name not in self.errors:
                    self.add_error(name, "Confirm this before saving a patient recording.")
        if cleaned.get("transcript") and cleaned.get("language") != "en":
            self.add_error("transcript", "Word-count estimation currently accepts an English transcript only.")
        if not self.errors and cleaned.get("recording"):
            try:
                self.measurements, self.quality_flags = measure_upload(cleaned["recording"], cleaned.get("transcript", ""))
            except forms.ValidationError as exc:
                self.add_error("recording", exc)
        return cleaned
