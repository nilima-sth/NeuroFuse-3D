"""Bounded local audio measurements and factual, deterministic comparisons."""

import io
import wave

from django.core.exceptions import ValidationError

METHOD_VERSION = "energy-descriptive-v1"
MAX_BYTES = 20 * 1024 * 1024


def measure_upload(upload, transcript=""):
    # Import only when this module is actually used; no model/provider imports.
    from ml.voice.biomarkers import energy_measurements, load_pcm_wav, participant_tokens

    if not upload or not upload.name.lower().endswith(".wav") or not 0 < upload.size <= MAX_BYTES:
        raise ValidationError("Upload a non-empty PCM WAV recording, 20 MB or smaller.")
    upload.seek(0)
    payload = upload.read(MAX_BYTES + 1)
    upload.seek(0)
    if len(payload) > MAX_BYTES:
        raise ValidationError("The recording exceeds 20 MB.")
    try:
        rate, samples, info = load_pcm_wav(io.BytesIO(payload), max_seconds=180)
    except (ValueError, OSError, EOFError, wave.Error) as exc:
        raise ValidationError("The file must contain readable, uncompressed PCM WAV audio up to 180 seconds.") from exc
    if info["channels"] != 1 or not 8000 <= rate <= 48000 or info["recording_seconds"] < 5:
        raise ValidationError("Use mono PCM WAV audio at 8–48 kHz, between 5 and 180 seconds long.")
    metrics = {**info, **energy_measurements(samples, rate, [(0, info["recording_seconds"])])}
    metrics.update(energy_threshold_dbfs=-40, frame_seconds=.025, minimum_internal_low_energy_seconds=.25)
    flags = []
    if metrics["participant_rms_dbfs"] is None or metrics["participant_rms_dbfs"] < -50:
        flags.append("Recording level is very low; repeat the sample before comparing measurements.")
    if metrics["clipping_fraction"] > .01:
        flags.append("More than 1% of samples are clipped; repeat at a lower microphone level.")
    if metrics["low_energy_fraction"] >= .95:
        flags.append("At least 95% of the recording is below the energy threshold; check the recording.")
    # Whole recordings have no speaker alignment; user confirms a single speaker.
    metrics["word_count"] = None
    metrics["words_per_minute"] = None
    if transcript.strip():
        tokens = participant_tokens(transcript)
        if not tokens:
            raise ValidationError("The supplied English transcript contains no analysable words.")
        metrics["word_count"] = len(tokens)
        metrics["words_per_minute"] = len(tokens) * 60 / info["recording_seconds"]
    return metrics, flags


def comparison_summary(current, previous):
    """No change threshold or diagnostic interpretation; conditions are explicit."""
    if current.quality_flags:
        return ["Recording quality limits comparison. Review the quality notices and collect another sample."]
    if previous is None:
        return ["This is the first saved voice assessment. No earlier recording is available for comparison."]
    if previous.quality_flags:
        return ["The previous assessment has recording-quality limitations. No comparison was generated."]
    if (current.task_reference, current.language, current.method_version) != (
        previous.task_reference, previous.language, previous.method_version
    ):
        return ["The previous assessment used a different task, language or measurement method. No comparison was generated."]
    if not current.comparison_conditions_confirmed:
        return ["Confirm the same prompt, microphone and recording conditions to compare with the previous assessment."]
    delta = (current.measurements["low_energy_fraction"] - previous.measurements["low_energy_fraction"]) * 100
    sentences = [f"Low-energy proportion changed by {delta:+.1f} percentage points from the previous saved assessment."]
    before, after = previous.measurements.get("words_per_minute"), current.measurements.get("words_per_minute")
    if before is not None and after is not None:
        sentences.append(f"Transcript words per recording minute changed from {before:.1f} to {after:.1f}.")
    sentences.append("These are descriptive changes; their clinical significance has not been established.")
    return sentences


def display_measurements(metrics):
    rows = [
        ("Recording duration", f"{metrics['recording_seconds']:.1f} seconds"),
        ("Sample rate", f"{metrics['sample_rate_hz']} Hz"),
        ("Low-energy proportion", f"{metrics['low_energy_fraction'] * 100:.1f}%"),
        ("Time above energy threshold", f"{metrics['above_threshold_seconds']:.1f} seconds"),
        ("Internal low-energy intervals", str(metrics["internal_low_energy_intervals"])),
        ("Internal low-energy intervals per minute", f"{metrics['low_energy_intervals_per_minute']:.1f}"),
        ("Clipped samples", f"{metrics['clipping_fraction'] * 100:.2f}%"),
    ]
    if metrics.get("words_per_minute") is not None:
        rows += [("Transcript word count (approximate)", str(metrics["word_count"])),
                 ("Transcript words per recording minute", f"{metrics['words_per_minute']:.1f}")]
    return rows
