"""Bounded local audio measurements and factual, deterministic comparisons."""

import io
import wave

from django.core.exceptions import ValidationError

METHOD_VERSION = "energy-descriptive-v1"
COOKIE_JAR_PROMPT_ID = "cookie-jar-picture-v1"
SYNTHETIC_DEMO_PROMPT_ID = "synthetic-tone-demo-v1"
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
    if current.measurements.get("demo_recording"):
        return ["Synthetic demo recording: this result is for checking the upload and measurement flow only."]
    if previous is not None and previous.measurements.get("demo_recording"):
        return ["The previous recording was a synthetic demo, so no patient comparison was made."]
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
        ("Quiet portions of the recording", f"{metrics['low_energy_fraction'] * 100:.1f}%"),
        ("Quiet stretches between louder parts", str(metrics["internal_low_energy_intervals"])),
    ]
    if metrics.get("longest_internal_low_energy_seconds") is not None:
        rows.append(("Longest quiet stretch between louder parts", f"{metrics['longest_internal_low_energy_seconds']:.1f} seconds"))
    if metrics.get("words_per_minute") is not None:
        rows += [("Words in supplied transcript (approximate)", str(metrics["word_count"])),
                 ("Transcript words per recording minute", f"{metrics['words_per_minute']:.1f}")]
    return rows


def clinician_explanation(metrics, quality_flags):
    """Plain-language, non-diagnostic context for the measurements actually made."""
    if metrics.get("demo_recording"):
        return ["This file contains synthetic sound, not speech. Its measurements only show that the upload and processing flow works."]
    if quality_flags:
        return [
            "Recording quality may affect these numbers. Check the notices below and consider collecting another sample before comparing visits."
        ]
    notes = []
    longest = metrics.get("longest_internal_low_energy_seconds")
    if longest is None:
        notes.append("This older assessment does not include the length of its longest quiet stretch.")
    elif longest > 0:
        notes.append(
            f"The longest quiet stretch between louder parts lasted {longest:.1f} seconds. "
            "It could reflect thinking time, a break in the task, or recording conditions. "
            "Ask about the context; this is not a diagnosis."
        )
    else:
        notes.append("No internal quiet stretch met this measurement rule. This does not rule out a communication concern.")
    if metrics.get("words_per_minute") is not None:
        notes.append(
            "The supplied transcript gives an approximate word count per recording minute. "
            "Compare it only with the same speaking task and similar recording conditions."
        )
    else:
        notes.append("No transcript was supplied, so this assessment does not measure word count or word choice.")
    return notes
