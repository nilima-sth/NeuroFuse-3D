"""Descriptive speech measurements; no classifier or clinical thresholds.

CHAT support is intentionally limited to main speaker tiers, continuations,
millisecond bullets, and common inline annotations. It is not a CLAN parser.
"""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

TIMESTAMP = re.compile(r"\x15(\d+)_(\d+)\x15")
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I)
FILLERS = frozenset({"uh", "um", "erm", "hmm"})


@dataclass(frozen=True)
class ChatTurn:
    speaker: str
    text: str
    intervals: tuple[tuple[float, float], ...]


def parse_chat(text: str) -> list[ChatTurn]:
    """Read main tiers only; dependent tiers/headers never enter lexical text."""
    tiers: list[tuple[str, str]] = []
    speaker: str | None = None
    pieces: list[str] = []

    def flush() -> None:
        if speaker is not None:
            tiers.append((speaker, " ".join(pieces)))

    for line in text.splitlines():
        match = re.match(r"^\*([A-Za-z0-9]+):\s*(.*)", line)
        if match:
            flush()
            speaker, body = match.groups()
            pieces = [body]
        elif line.startswith(("%", "@")):
            flush()
            speaker, pieces = None, []
        elif line[:1].isspace() and speaker is not None:
            pieces.append(line.strip())
    flush()
    return [
        ChatTurn(
            speaker=who.upper(), text=body,
            intervals=tuple((int(a) / 1000, int(b) / 1000) for a, b in TIMESTAMP.findall(body)),
        )
        for who, body in tiers
    ]


def participant_tokens(text: str) -> list[str]:
    """Keep spoken forms, excluding CHAT labels, codes, fillers and unintelligibles.

    Repeated spoken forms remain. Repetition markers are counted separately.
    Lexical diversity is length dependent and only a descriptive proxy.
    """
    text = TIMESTAMP.sub(" ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\(([a-z]+)\)", r"\1", text, flags=re.I)  # goin(g) -> going
    text = re.sub(r"\([^)]*\)", "", text)  # timed pauses removed
    text = re.sub(r"(?:&[^\s<>]+|\+[^\s<>]+|@[^\s<>]+)", " ", text)
    text = re.sub(r"\b0[a-z]+\b", " ", text, flags=re.I)  # CHAT omitted-word notation
    return [token.lower() for token in TOKEN.findall(text) if token.lower() not in {"xxx", "yyy", "www"}]


def transcript_measurements(turns: list[ChatTurn]) -> dict:
    participant = [turn for turn in turns if turn.speaker == "PAR"]
    if not participant:
        raise ValueError("CHAT transcript has no participant tier")
    tokens = [word for turn in participant for word in participant_tokens(turn.text)]
    if not tokens:
        raise ValueError("CHAT participant tiers have no analysable words")
    return {
        "participant_turns": len(participant),
        "interviewer_turns": sum(turn.speaker == "INV" for turn in turns),
        "participant_word_count": len(tokens),
        "participant_unique_words": len(set(tokens)),
        "participant_type_token_ratio": len(set(tokens)) / len(tokens),
        "participant_filler_markers": sum(
            len(re.findall(r"&-?(?:uh|um|erm|hmm)\b", turn.text, re.I)) for turn in participant
        ),
        "participant_filler_tokens": sum(token in FILLERS for token in tokens),
        "participant_repetition_markers": sum(turn.text.count("[/]") for turn in participant),
        "participant_retracing_markers": sum(turn.text.count("[//]") for turn in participant),
        "participant_timed_turn_fraction": sum(bool(turn.intervals) for turn in participant) / len(participant),
    }


def load_pcm_wav(path: Path | BinaryIO, max_seconds: float = 600) -> tuple[int, np.ndarray, dict]:
    """Decode bounded PCM without normalization, preserving level and silence."""
    with wave.open(str(path) if isinstance(path, Path) else path, "rb") as source:
        rate, channels, width, count = (
            source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()
        )
        if rate <= 0 or channels not in (1, 2) or width not in (1, 2, 3, 4) or count <= 0:
            raise ValueError("Unsupported or empty PCM WAV")
        if count / rate > max_seconds:
            raise ValueError("PCM WAV exceeds duration limit")
        raw = source.readframes(count)
    if len(raw) != count * channels * width:
        raise ValueError("PCM WAV payload is truncated")
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128
    elif width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        values = (values ^ 0x800000) - 0x800000
        samples = values.astype(np.float64) / 8388608
    else:
        samples = np.frombuffer(raw, dtype=f"<i{width}").astype(np.float64) / (2 ** (width * 8 - 1))
    clipping = float(np.mean(np.abs(samples) >= 0.999))
    samples = samples.reshape(-1, channels).mean(axis=1)
    return rate, samples, {"sample_rate_hz": rate, "channels": channels, "sample_width_bits": width * 8,
                           "recording_seconds": count / rate, "clipping_fraction": clipping}


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def aligned_participant_windows(turns: list[ChatTurn], duration: float) -> tuple[list, dict]:
    """Reject invalid/multi-bullet turns and turns overlapping another speaker.

    CHAT timestamps are annotations, not verified speaker diarization. Untimed
    interviewer speech cannot be located and is reported as a limitation.
    """
    other = [interval for turn in turns if turn.speaker != "PAR" for interval in turn.intervals
             if 0 <= interval[0] < interval[1] <= duration]
    windows, word_count = [], 0
    invalid, overlapping, untimed, multi = 0, 0, 0, 0
    for turn in turns:
        if turn.speaker != "PAR":
            continue
        if not turn.intervals:
            untimed += 1
            continue
        if len(turn.intervals) != 1:
            multi += 1
            continue
        start, end = turn.intervals[0]
        if not 0 <= start < end <= duration:
            invalid += 1
            continue
        if any(start < b and end > a for a, b in other):
            overlapping += 1
            continue
        windows.append((start, end))
        word_count += len(participant_tokens(turn.text))
    merged = merge_intervals(windows)
    seconds = sum(end - start for start, end in merged)
    # Overlapping PAR annotations would double-count words, so suppress rate.
    par_overlap = len(merged) < len(windows) and sum(b - a for a, b in windows) > seconds + 1e-8
    return merged, {
        "analysed_participant_turns": len(windows), "untimed_participant_turns": untimed,
        "invalid_timestamp_turns": invalid, "multiple_timestamp_turns": multi,
        "other_speaker_overlap_turns": overlapping,
        "untimed_other_speaker_turns": sum(t.speaker != "PAR" and not t.intervals for t in turns),
        "overlapping_participant_timestamps": int(par_overlap),
        "participant_window_seconds": seconds,
        "timed_participant_words_per_minute": word_count * 60 / seconds if seconds and not par_overlap else None,
    }


def energy_measurements(
    samples: np.ndarray, rate: int, windows: list[tuple[float, float]],
    threshold_dbfs: float = -40, frame_seconds: float = 0.025, min_pause_seconds: float = 0.25,
) -> dict:
    """Measure raw frame energy. Low energy is not proof of a linguistic pause.

    Only internal low-energy runs >= min_pause_seconds count as intervals;
    leading/trailing low energy and boundaries between CHAT turns do not.
    """
    if not np.isfinite(threshold_dbfs) or not -120 <= threshold_dbfs <= 0:
        raise ValueError("Energy threshold must be finite and between -120 and 0 dBFS")
    if rate <= 0 or frame_seconds <= 0 or min_pause_seconds <= 0:
        raise ValueError("Frame and minimum interval durations must be positive")
    frame = max(1, round(frame_seconds * rate))
    threshold = 10 ** (threshold_dbfs / 20)
    total_samples, low_samples, square_sum, interval_count, peak = 0, 0, 0.0, 0, 0.0
    longest_internal_low_energy_samples = 0
    for start, end in windows:
        segment = samples[round(start * rate):round(end * rate)]
        if not segment.size:
            continue
        total_samples += segment.size
        square_sum += float(np.dot(segment, segment))
        peak = max(peak, float(np.max(np.abs(segment))))
        low, lengths = [], []
        for offset in range(0, segment.size, frame):
            block = segment[offset:offset + frame]
            is_low = float(np.sqrt(np.mean(block ** 2))) < threshold
            low.append(is_low)
            lengths.append(block.size)
            if is_low:
                low_samples += block.size
        run = 0
        for index, is_low in enumerate(low):
            if is_low:
                run += lengths[index]
            else:
                if run / rate >= min_pause_seconds and index > 0:
                    first = index - 1
                    while first >= 0 and low[first]:
                        first -= 1
                    if first >= 0:
                        interval_count += 1
                        longest_internal_low_energy_samples = max(longest_internal_low_energy_samples, run)
                run = 0
    duration = total_samples / rate
    rms = float(np.sqrt(square_sum / total_samples)) if total_samples else 0
    return {
        "energy_window_seconds": duration,
        "participant_rms_dbfs": 20 * float(np.log10(rms)) if rms > 0 else None,
        "participant_peak_dbfs": 20 * float(np.log10(peak)) if peak > 0 else None,
        "low_energy_fraction": low_samples / total_samples if total_samples else None,
        "above_threshold_seconds": (total_samples - low_samples) / rate if total_samples else None,
        "internal_low_energy_intervals": interval_count if total_samples else None,
        "longest_internal_low_energy_seconds": longest_internal_low_energy_samples / rate if total_samples else None,
        "low_energy_intervals_per_minute": interval_count * 60 / duration if duration else None,
    }
