import json
import logging

import numpy as np
import pandas as pd

from .audio import extract_audio_feature_values, preprocess_audio
from .config import (
    CFG,
    VOICE_DEBUG_FEATURES,
    VOICE_MAX_OUTLIER_RATE_FOR_DECISION,
    VOICE_MIN_DURATION_SECONDS,
    VOICE_MIN_RELIABILITY_FOR_DECISION,
    VOICE_MIN_TRANSCRIPT_WORDS,
    VOICE_OPTIONAL_FORM_COLUMNS,
    VOICE_RECOMMENDED_DURATION_SECONDS,
)
from .ensemble import get_voice_pipeline
from .features import extract_transcript_features
from .transcription import resolve_transcript
from .utils import clamp, coerce_optional_number, tokenize_text

LOGGER = logging.getLogger(__name__)


def _validate_voice_gate(diagnostics, metadata_features, transcript_word_count, transcript_text):
    if not CFG.gate_enabled:
        return

    failures = []
    duration = float(diagnostics.get("duration_seconds") or 0.0)
    voiced = float(diagnostics.get("voiced_seconds") or 0.0)
    snr_db = float(diagnostics.get("snr_db") or 0.0)
    clipped_ratio = float(diagnostics.get("clipped_ratio") or 0.0)
    silence_ratio = float(diagnostics.get("silence_ratio") or 1.0)

    if duration < CFG.gate_min_duration:
        failures.append(f"Recording is too short ({duration:.1f}s). Minimum required is {CFG.gate_min_duration:.0f}s.")
    if duration > CFG.gate_max_duration:
        failures.append(f"Recording is too long ({duration:.1f}s). Maximum allowed is {CFG.gate_max_duration:.0f}s.")
    if voiced < CFG.gate_min_voiced:
        failures.append(f"Voiced speech is too short ({voiced:.1f}s). Minimum required is {CFG.gate_min_voiced:.0f}s.")
    if snr_db < CFG.gate_min_snr_db:
        failures.append(
            f"Audio quality is too noisy (SNR {snr_db:.1f} dB). Minimum required is {CFG.gate_min_snr_db:.1f} dB."
        )
    if clipped_ratio > CFG.gate_max_clipping:
        failures.append(
            f"Audio clipping is too high ({clipped_ratio * 100:.1f}%). Keep recording input level lower and retry."
        )
    if silence_ratio > CFG.gate_max_silence:
        failures.append(
            f"Too much silence was detected ({silence_ratio * 100:.1f}%). Please speak continuously during the clip."
        )

    age = metadata_features.get("age")
    sex = metadata_features.get("sex")
    mmse = metadata_features.get("mmse")

    if age is None or pd.isna(age):
        failures.append("Age is required for voice screening.")
    elif not (CFG.gate_age_min <= float(age) <= CFG.gate_age_max):
        failures.append(f"Age must be between {CFG.gate_age_min:.0f} and {CFG.gate_age_max:.0f} for this voice model.")

    if sex is None or pd.isna(sex):
        failures.append("Sex is required for voice screening.")
    elif int(float(sex)) not in {0, 1}:
        failures.append("Sex must be coded as 0 (Male) or 1 (Female).")

    if CFG.gate_require_mmse:
        if mmse is None or pd.isna(mmse):
            failures.append("MMSE is required for voice screening.")
        elif not (CFG.gate_mmse_min <= float(mmse) <= CFG.gate_mmse_max):
            failures.append(f"MMSE must be between {CFG.gate_mmse_min:.0f} and {CFG.gate_mmse_max:.0f}.")

    if CFG.gate_require_transcript:
        if not transcript_text:
            failures.append("Transcript is required. Please provide transcript or ensure ASR is available.")
        elif transcript_word_count < CFG.gate_min_words:
            failures.append(
                f"Transcript is too short ({transcript_word_count} words). Minimum required is {CFG.gate_min_words} words."
            )

    if failures:
        raise ValueError("Voice screening quality gate failed: " + " ".join(failures))


def predict_voice(raw_bytes, metadata):
    sample_rate, processed_audio = preprocess_audio(raw_bytes)
    audio_features, diagnostics = extract_audio_feature_values(sample_rate, processed_audio)
    transcript_result = resolve_transcript(raw_bytes, metadata)
    transcript_word_count = len(tokenize_text(transcript_result.text)) if transcript_result.text else 0

    combined_features = dict(audio_features)
    transcript_features_used = False
    transcript_features = {}

    if transcript_result.text:
        transcript_features = extract_transcript_features(
            transcript_result.text,
            diagnostics["duration_seconds"],
            ai_tokens=transcript_result.tokens,
            ai_pos_tags=transcript_result.pos_tags,
        )
        combined_features.update(transcript_features)
        transcript_features_used = True

    for key in VOICE_OPTIONAL_FORM_COLUMNS:
        combined_features[key] = coerce_optional_number(metadata.get(key))

    _validate_voice_gate(
        diagnostics=diagnostics,
        metadata_features={
            "age": combined_features.get("age"),
            "sex": combined_features.get("sex"),
            "mmse": combined_features.get("mmse"),
        },
        transcript_word_count=transcript_word_count,
        transcript_text=transcript_result.text,
    )

    ensemble = get_voice_pipeline()
    prediction = ensemble.predict(combined_features)
    coverage_values = list(prediction["provider_coverages"].values())

    warnings = list(transcript_result.warnings)
    if not transcript_result.text:
        warnings.append(
            "Prediction is now based on the stable live feature set only: acoustic measures plus any age/sex/MMSE values you provide."
        )
    if prediction["reliability"]["required_coverage"] < 1.0:
        warnings.append("Some key model features were missing, so the prediction may be less stable.")
    if prediction["reliability"]["outlier_rate"] > 0.25:
        warnings.append("Some live audio features were outside the training range and were clipped for stability.")
    if prediction["reliability"]["provider_disagreement"] > 0.10:
        warnings.append(
            "The provider models disagreed more than usual on this sample, so the final score was softened."
        )

    reliability_score = prediction["reliability"]["score"]
    outlier_rate = prediction["reliability"]["outlier_rate"]
    transcript_confidence = transcript_result.confidence
    feature_coverage = float(np.mean(coverage_values)) if coverage_values else 0.0
    weak_sample = (
        diagnostics["duration_seconds"] < VOICE_MIN_DURATION_SECONDS
        or diagnostics["voiced_seconds"] < 2.5
        or feature_coverage < 0.65
        or outlier_rate > VOICE_MAX_OUTLIER_RATE_FOR_DECISION
        or (transcript_result.text and transcript_word_count < VOICE_MIN_TRANSCRIPT_WORDS)
    )

    reliability_for_decision = reliability_score * clamp(0.65 + 0.35 * transcript_confidence, 0.65, 1.0)
    if weak_sample and reliability_for_decision < VOICE_MIN_RELIABILITY_FOR_DECISION:
        prediction["label"] = "Inconclusive"
        warnings.append(
            "This sample did not match the training data reliably enough for a confident voice-based screening result."
        )
    elif (prediction["probability"] / 100.0) >= ensemble.decision_threshold:
        prediction["label"] = "Alzheimer's Likely"
    else:
        prediction["label"] = "Alzheimer's Unlikely"

    if diagnostics["duration_seconds"] < VOICE_RECOMMENDED_DURATION_SECONDS:
        warnings.append(
            "Try a longer recording for better stability. Around 20-45 seconds usually works better than a very short clip."
        )
    if transcript_result.text and transcript_word_count < VOICE_MIN_TRANSCRIPT_WORDS:
        warnings.append("The transcript was very short, so the language-based features were limited for this sample.")

    prediction.update(
        {
            "feature_coverage": feature_coverage * 100,
            "audio_features": audio_features,
            "diagnostics": diagnostics,
            "transcript": transcript_result.text,
            "transcript_source": transcript_result.source,
            "transcript_word_count": transcript_word_count,
            "transcript_confidence": transcript_confidence * 100,
            "warnings": warnings,
            "transcript_features_used": transcript_features_used,
            "transcript_features": transcript_features,
            "extracted_features": combined_features,
            "model_source": ensemble.model_source,
            "coverage_note": (
                "The live scorer uses the deployed Xunfei TOP-15 voice/language feature set. "
                "A transcript helps compute language-derived features more reliably."
            ),
        }
    )

    feature_log_payload = {
        "transcript_source": transcript_result.source,
        "transcript_word_count": transcript_word_count,
        "transcript_preview": transcript_result.text[:240],
        "audio_features": audio_features,
        "transcript_features": transcript_features,
        "all_extracted_features": combined_features,
        "sanitized_features": prediction.get("sanitized_features", {}),
        "diagnostics": diagnostics,
        "prediction_label": prediction["label"],
        "prediction_probability": prediction["probability"],
        "primary_provider": prediction.get("primary_provider"),
    }
    feature_log_message = json.dumps(feature_log_payload, ensure_ascii=False)
    LOGGER.warning("voice_features_extracted %s", feature_log_message)
    if VOICE_DEBUG_FEATURES:
        print(f"voice_features_extracted {feature_log_message}", flush=True)

    return prediction
