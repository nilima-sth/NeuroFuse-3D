"""Training-only ADReSS descriptive analysis, isolated from legacy inference."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .biomarkers import (
    aligned_participant_windows,
    energy_measurements,
    load_pcm_wav,
    parse_chat,
    transcript_measurements,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"cc": "control", "cd": "alzheimers"}
MEASURES = (
    "recording_seconds", "participant_window_seconds", "participant_timed_turn_fraction",
    "participant_word_count", "participant_type_token_ratio", "participant_filler_markers",
    "participant_filler_tokens",
    "participant_repetition_markers", "participant_retracing_markers", "interviewer_turns",
    "timed_participant_words_per_minute", "participant_rms_dbfs", "low_energy_fraction",
    "above_threshold_seconds", "low_energy_intervals_per_minute", "clipping_fraction",
)
LIMITATIONS = [
    "Descriptive feasibility analysis only: no classifier, diagnostic accuracy, clinical cutoff or decline inference.",
    "Official test data are excluded. Group differences do not establish diagnostic validity.",
    "CHAT-aligned windows are not verified speaker diarization. Untimed interviewer speech may remain.",
    "Only single-bullet PAR turns with in-bounds timestamps and no known other-speaker overlap enter audio analysis.",
    "Untimed/excluded turns remain in transcript counts but not in timed word rate. Timestamp coverage is reported.",
    "Low energy uses a fixed raw dBFS threshold; microphone level, noise and preprocessing affect it.",
    "Above-threshold energy is not validated voiced speech. Internal low-energy intervals are not proven linguistic pauses.",
    "Timed words/minute includes silence inside selected PAR windows; it is not articulation rate.",
    "CHAT tokenization is approximate, not CLAN validated. Counts retain spoken repetitions; type-token ratio depends on length.",
    "Filler markers count &uh/&-uh-style annotations; markers and lexical fillers use the English set uh, um, erm, hmm.",
    "Single recordings cannot validate longitudinal change thresholds. English task findings do not establish Nepali validity.",
    "Age, sex and MMSE are used only for metadata completeness checks; no demographic or cognitive classifier is fitted.",
    "Private participant manifest and features must remain outside Git; dataset use remains subject to its agreement.",
]


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> Path:
    if not path.resolve().is_relative_to(root):
        raise ValueError("Dataset symlink escapes the training directory")
    return path


def validate_training_root(root: Path) -> Path:
    root = root.resolve()
    if root.name.lower() != "train" or any(
        part.lower() in {"test", "testing", "adress-is2020-test"} for part in root.parts
    ):
        raise ValueError("Provide the extracted official train directory; test data are not accepted")
    required = [root / f"{group}_meta_data.txt" for group in GROUPS]
    required += [root / folder / group for folder in ("Full_wave_enhanced_audio", "transcription") for group in GROUPS]
    if not all(_inside(path, root).exists() for path in required):
        raise ValueError("Training directory is missing the required ADReSS files")
    return root


def _metadata(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if reader.fieldnames is None or [name.strip().lower() for name in reader.fieldnames] != ["id", "age", "gender", "mmse"]:
            raise ValueError("Unexpected ADReSS metadata header")
        records = []
        for row in reader:
            if None in row:
                raise ValueError("Malformed metadata record")
            records.append({key.strip().lower(): (value or "").strip() for key, value in row.items()})
    if any(not row["id"] for row in records) or len({row["id"] for row in records}) != len(records):
        raise ValueError("Empty or duplicate metadata participant IDs")
    if any(not all(c.isalnum() or c in "_-" for c in row["id"]) for row in records):
        raise ValueError("Unsafe metadata participant identifier")
    return records


def _summary(values: list) -> dict:
    valid = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not valid:
        return {"n": 0, "missing": len(values)}
    return {"n": len(valid), "missing": len(values) - len(valid),
            "mean": float(np.mean(valid)), "median": float(np.median(valid)),
            "q25": float(np.quantile(valid, .25)), "q75": float(np.quantile(valid, .75)),
            "min": min(valid), "max": max(valid)}


def analyse_training(root: Path, expected_per_class: int = 54, threshold_dbfs: float = -40) -> tuple[list[dict], dict]:
    """Process one full recording/person; normalized chunks are never samples."""
    root = validate_training_root(root)
    if expected_per_class < 1 or not np.isfinite(threshold_dbfs) or not -120 <= threshold_dbfs <= 0:
        raise ValueError("Invalid participant count or energy threshold")
    manifest, integrity, seen_ids = [], {}, set()
    audio_hashes, transcript_hashes = [], []
    for group, label in GROUPS.items():
        records = _metadata(root / f"{group}_meta_data.txt")
        ids = {row["id"] for row in records}
        if ids & seen_ids:
            raise ValueError("Participant occurs in both class metadata files")
        seen_ids |= ids
        audio_paths = {_inside(p, root).stem: p for p in (root / "Full_wave_enhanced_audio" / group).glob("*.wav")}
        text_paths = {_inside(p, root).stem: p for p in (root / "transcription" / group).glob("*.cha")}
        integrity[label] = {
            "metadata_participants": len(ids), "expected_participants": expected_per_class,
            "full_recordings": len(audio_paths), "transcripts": len(text_paths),
            "missing_audio": len(ids - audio_paths.keys()), "missing_transcripts": len(ids - text_paths.keys()),
            "orphan_audio": len(audio_paths.keys() - ids), "orphan_transcripts": len(text_paths.keys() - ids),
            "missing_mmse": sum(row["mmse"].lower() in {"", "na", "nan", "n/a"} for row in records),
            "missing_age": sum(row["age"].lower() in {"", "na", "nan", "n/a"} for row in records),
            "missing_gender": sum(row["gender"].lower() in {"", "na", "nan", "n/a"} for row in records),
        }
        for record in sorted(records, key=lambda row: row["id"]):
            participant = record["id"]
            row = {"participant_id": participant, "group": label, "split": "train",
                   "status": "failed", "failure_reason": "", "quality_flags": ""}
            if participant not in audio_paths or participant not in text_paths:
                row["failure_reason"] = "missing_modality"
                manifest.append(row)
                continue
            wav, chat = audio_paths[participant], text_paths[participant]
            row.update(audio_path=str(wav.relative_to(root)), transcript_path=str(chat.relative_to(root)))
            try:
                row.update(audio_sha256=_hash(wav), transcript_sha256=_hash(chat))
                audio_hashes.append(row["audio_sha256"])
                transcript_hashes.append(row["transcript_sha256"])
                turns = parse_chat(chat.read_text(encoding="utf-8-sig", errors="strict"))
                row.update(transcript_measurements(turns))
                rate, audio, audio_info = load_pcm_wav(wav)
                row.update(audio_info)
                windows, alignment = aligned_participant_windows(turns, row["recording_seconds"])
                row.update(alignment)
                if not windows:
                    row["failure_reason"] = "no_valid_participant_audio_windows"
                    manifest.append(row)
                    continue
                row.update(energy_measurements(audio, rate, windows, threshold_dbfs=threshold_dbfs))
                flags = []
                if row["participant_rms_dbfs"] is None or row["participant_rms_dbfs"] < -50:
                    flags.append("low_recording_level")
                if row["clipping_fraction"] > .01:
                    flags.append("clipping_above_1_percent")
                if row["participant_window_seconds"] < 5:
                    flags.append("less_than_5_seconds_aligned_audio")
                if row["participant_timed_turn_fraction"] < 1:
                    flags.append("partial_timestamp_coverage")
                if row["other_speaker_overlap_turns"]:
                    flags.append("known_speaker_overlap_excluded")
                if row["invalid_timestamp_turns"]:
                    flags.append("invalid_timestamps_excluded")
                if row["overlapping_participant_timestamps"]:
                    flags.append("overlapping_par_timestamps_rate_suppressed")
                row.update(status="measured", quality_flags=";".join(flags))
            except (ValueError, OSError, EOFError, UnicodeError, wave.Error):
                # Exception text can contain local paths or transcript fragments.
                row["failure_reason"] = "invalid_audio_or_transcript"
            manifest.append(row)
    successful = [row for row in manifest if row["status"] == "measured"]
    duplicate_audio = len(audio_hashes) - len(set(audio_hashes))
    duplicate_text = len(transcript_hashes) - len(set(transcript_hashes))
    complete = len(successful) == expected_per_class * 2 and not duplicate_audio and not duplicate_text and all(
        item["metadata_participants"] == expected_per_class
        and not any(item[key] for key in ("missing_audio", "missing_transcripts", "orphan_audio", "orphan_transcripts"))
        for item in integrity.values()
    )
    report = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": "train", "test_data_read": False, "classification_performed": False,
        "integrity_passed": complete, "participants": len(manifest), "measured": len(successful),
        "failed": len(manifest) - len(successful), "integrity": integrity,
        "duplicate_audio_files": duplicate_audio, "duplicate_transcript_files": duplicate_text,
        "provenance": {
            "python_version": sys.version.split()[0], "numpy_version": np.__version__,
            "source_sha256": {name: _hash(Path(__file__).with_name(name)) for name in (
                "biomarkers.py", "adress_feasibility.py")},
            "metadata_sha256": {f"{group}_meta_data.txt": _hash(root / f"{group}_meta_data.txt") for group in GROUPS},
        },
        "protocol": {"energy_threshold_dbfs": threshold_dbfs, "frame_seconds": .025,
                     "minimum_internal_low_energy_seconds": .25, "max_recording_seconds": 600,
                     "audio_normalized": False, "sample_unit": "participant", "model_fitted": False},
        "groups": {}, "limitations": LIMITATIONS,
    }
    for label in GROUPS.values():
        rows = [row for row in successful if row["group"] == label]
        flags = sorted({flag for row in rows for flag in row["quality_flags"].split(";") if flag})
        report["groups"][label] = {
            "n": len(rows),
            "quality_flag_counts": {flag: sum(flag in row["quality_flags"].split(";") for row in rows) for flag in flags},
            "alignment_totals": {key: sum(row[key] for row in rows) for key in (
                "participant_turns", "analysed_participant_turns", "untimed_participant_turns",
                "invalid_timestamp_turns", "multiple_timestamp_turns", "other_speaker_overlap_turns",
                "untimed_other_speaker_turns", "overlapping_participant_timestamps")},
            "measurements": {key: _summary([row.get(key) for row in rows]) for key in MEASURES},
        }
    return manifest, report


def render_report(report: dict) -> str:
    lines = ["# Stream 2: ADReSS training biomarker feasibility", "",
             f"Measured {report['measured']} of {report['participants']} participants; failures: {report['failed']}.",
             f"Dataset integrity passed: {report['integrity_passed']}. Official test data read: False.", "",
             "## Protocol", "",
             "One full recording and participant-only CHAT transcript per participant. No model fitted.",
             f"Raw audio energy threshold: {report['protocol']['energy_threshold_dbfs']} dBFS; "
             "25 ms frames; internal low-energy runs at least 250 ms. No denoising or normalization.", "",
             "Participant audio windows use CHAT timestamps; known other-speaker overlaps are excluded.", "",
             "## Group comparison", "",
             "Values are median [25th, 75th percentile]. Available sample counts are shown.", "",
             "| Measurement | Control | Alzheimer's |", "|---|---:|---:|"]
    for key in MEASURES:
        cells = []
        for label in GROUPS.values():
            stats = report["groups"][label]["measurements"][key]
            cells.append(f"{stats['median']:.3f} [{stats['q25']:.3f}, {stats['q75']:.3f}] (n={stats['n']})"
                         if stats["n"] else "Unavailable")
        lines.append(f"| {key} | {' | '.join(cells)} |")
    lines += ["", "## Alignment and quality", ""]
    for label, group in report["groups"].items():
        lines += [f"### {label}", "", f"Participants measured: {group['n']}.", ""]
        lines += [f"- {key}: {value}" for key, value in group["alignment_totals"].items()]
        lines += [f"- Quality flag {key}: {value}" for key, value in group["quality_flag_counts"].items()]
        lines.append("")
    lines += ["## Interpretation", "",
              "These distributions assess technical feasibility and potential confounding. They do not validate "
              "biomarker reliability, a diagnostic threshold, or clinical benefit. Compare interviewer turns, "
              "recording length, timestamp coverage and signal level before interpreting group differences.", "",
              "Recording duration, sample rate and clipping can support technical sample checks after unit testing. "
              "Energy and transcript measurements remain descriptive estimates requiring validation against "
              "manual annotations before clinical interpretation. No longitudinal rule is derived here.", "",
              "## Limitations", ""]
    lines += [f"- {limitation}" for limitation in report["limitations"]]
    return "\n".join(lines) + "\n"


def write_outputs(output: Path, manifest: list[dict], report: dict) -> None:
    """Create a new private output directory, never overwrite an earlier run."""
    output = output.resolve()
    if output.is_relative_to(PROJECT_ROOT) and not output.is_relative_to(PROJECT_ROOT / "outputs"):
        raise ValueError("Inside the repository, private reports must be under ignored outputs/")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    columns = sorted({key for row in manifest for key in row})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(manifest)
    report = {**report, "participant_manifest_sha256": hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()}
    for name, content in {
        "participant_manifest.csv": buffer.getvalue(),
        "aggregate_report.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
        "FEASIBILITY_REPORT.md": render_report(report),
    }.items():
        with os.fdopen(os.open(output / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            handle.write(content)
