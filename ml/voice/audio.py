import io
from math import gcd

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .config import VOICE_TARGET_SR


def frame_audio(audio, frame_length, hop_length):
    if len(audio) == 0:
        return np.zeros((0, frame_length), dtype=np.float32)
    if len(audio) < frame_length:
        audio = np.pad(audio, (0, frame_length - len(audio)))
    starts = range(0, len(audio) - frame_length + 1, hop_length)
    frames = [audio[start : start + frame_length] for start in starts]
    if not frames:
        frames = [audio[:frame_length]]
    return np.asarray(frames, dtype=np.float32)


def mask_to_sample_bounds(mask, frame_length, hop_length, sample_count):
    if mask.size == 0 or not np.any(mask):
        return 0, sample_count
    indices = np.flatnonzero(mask)
    start = max(0, int(indices[0] * hop_length))
    end = min(sample_count, int(indices[-1] * hop_length + frame_length))
    return start, end


def contiguous_run_lengths(mask, hop_seconds):
    runs, run = [], 0
    for value in mask:
        if value:
            run += 1
        elif run:
            runs.append(run * hop_seconds)
            run = 0
    if run:
        runs.append(run * hop_seconds)
    return runs


def load_wav_audio(raw_bytes):
    try:
        sample_rate, audio = wavfile.read(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Upload a PCM WAV file for voice analysis.") from exc

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        max_value = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / max_value
    else:
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio)) or 1.0
        if peak > 1.5:
            audio = audio / peak

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return int(sample_rate), audio


def preprocess_audio(raw_bytes):
    sample_rate, audio = load_wav_audio(raw_bytes)
    if audio.size == 0:
        raise ValueError("The uploaded WAV file is empty.")

    audio = audio - np.mean(audio)

    if sample_rate != VOICE_TARGET_SR:
        common_divisor = gcd(sample_rate, VOICE_TARGET_SR)
        audio = signal.resample_poly(audio, VOICE_TARGET_SR // common_divisor, sample_rate // common_divisor)
        sample_rate = VOICE_TARGET_SR

    if len(audio) > 128:
        b, a = signal.butter(4, 60 / (sample_rate / 2), btype="highpass")
        audio = signal.filtfilt(b, a, audio)
    if len(audio) > 31:
        audio = signal.wiener(audio, mysize=31)

    noise_floor = float(np.percentile(np.abs(audio), 20))
    audio = np.sign(audio) * np.maximum(np.abs(audio) - noise_floor * 0.8, 0.0)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    frame_length = max(400, int(sample_rate * 0.025))
    hop_length = max(160, int(sample_rate * 0.01))
    frames = frame_audio(audio, frame_length, hop_length)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    threshold = max(float(np.percentile(rms, 35) * 1.25), float(rms.max() * 0.12), 1e-4)
    voiced_mask = rms > threshold
    if np.any(voiced_mask):
        smoothed = np.convolve(voiced_mask.astype(np.float32), np.ones(7, dtype=np.float32), mode="same") >= 2
        start, end = mask_to_sample_bounds(smoothed, frame_length, hop_length, len(audio))
        audio = audio[start:end]

    if len(audio) < int(sample_rate * 0.4):
        raise ValueError("Please upload a longer speech sample. Around 8-45 seconds of natural speech works best.")

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    return sample_rate, audio.astype(np.float32)


def extract_audio_feature_values(sample_rate, audio):
    frame_length = max(400, int(sample_rate * 0.025))
    hop_length = max(160, int(sample_rate * 0.01))
    hop_seconds = hop_length / sample_rate
    total_duration = len(audio) / sample_rate

    frames = frame_audio(audio, frame_length, hop_length)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    intensity_db = 20 * np.log10(rms + 1e-8)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    voiced_threshold = max(float(np.percentile(rms, 40) * 1.15), float(rms.max() * 0.14), 1e-4)
    voiced_mask = (rms > voiced_threshold) & (zcr < 0.30)
    if not np.any(voiced_mask):
        voiced_mask = rms > max(float(rms.max() * 0.20), 1e-4)

    voiced_runs = contiguous_run_lengths(voiced_mask, hop_seconds)
    pause_runs = contiguous_run_lengths(~voiced_mask, hop_seconds)
    voiced_duration = float(np.sum(voiced_mask) * hop_seconds)
    pause_duration = max(0.0, total_duration - voiced_duration)
    silence_ratio = float(pause_duration / max(total_duration, 1e-6))
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.985))
    noise_ref = np.percentile(rms, 20) if rms.size else 1e-6
    signal_ref = np.percentile(rms, 80) if rms.size else 1e-6
    snr_db = float(20 * np.log10((signal_ref + 1e-8) / (noise_ref + 1e-8)))

    envelope = signal.savgol_filter(intensity_db, 7, 2) if intensity_db.size >= 7 else intensity_db
    min_peak_distance = max(1, int(0.12 / hop_seconds))
    peaks, _ = signal.find_peaks(envelope, distance=min_peak_distance, prominence=0.75)
    rst = float(len(peaks) / max(total_duration, 1e-6))

    voiced_rate = float(len(voiced_runs) / max(total_duration, 1e-6))

    feature_values = {
        "CTP_RST(-/s)": rst,
        "CTP_Voiced Rate(1/s)": voiced_rate,
    }

    diagnostics = {
        "sample_rate": sample_rate,
        "duration_seconds": total_duration,
        "voiced_seconds": voiced_duration,
        "pause_seconds": pause_duration,
        "silence_ratio": silence_ratio,
        "clipped_ratio": clipped_ratio,
        "snr_db": snr_db,
        "pitch_frames": 0,
        "voiced_segments": len(voiced_runs),
        "pause_segments": len(pause_runs),
    }

    return feature_values, diagnostics
