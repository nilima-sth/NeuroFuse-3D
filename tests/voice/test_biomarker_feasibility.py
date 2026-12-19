"""Synthetic-only checks: privacy, cohort boundaries, CHAT parsing and measurements."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from ml.voice.adress_feasibility import analyse_training, validate_training_root, write_outputs
from ml.voice.biomarkers import (
    aligned_participant_windows,
    energy_measurements,
    load_pcm_wav,
    parse_chat,
    participant_tokens,
    transcript_measurements,
)


def wav(path: Path, signal: np.ndarray, rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1 if signal.ndim == 1 else signal.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((signal * 32767).astype("<i2").tobytes())


class BiomarkerTests(unittest.TestCase):
    def test_only_participant_words_and_main_tier_continuations(self):
        turns = parse_chat(
            "@Comment: secret header\n*INV:\tsecret interviewer\n"
            "*PAR:\tboy takes\n\tcookies . \x150_2000\x15\n"
            "%mor:\tsecret dependent tier\n\tsecret dependent continuation\n"
            "*PAR:\tmother . \x152000_3000\x15\n@End\n"
        )
        values = transcript_measurements(turns)
        self.assertEqual(values["participant_word_count"], 4)
        self.assertEqual(values["interviewer_turns"], 1)
        self.assertEqual(values["participant_timed_turn_fraction"], 1)

    def test_annotations_fillers_and_unintelligibles_not_lexical_words(self):
        tokens = participant_tokens("<boy boy> [/] goin(g) [* error] [: girl] &-um &+s 0the xxx yyy www (.) +... \x150_100\x15")
        self.assertEqual(tokens, ["boy", "boy", "going"])

    def test_participant_filler_and_repair_counts(self):
        metrics = transcript_measurements(parse_chat("*INV: &-um [/] uh\n*PAR: &-um &uh &-laugh boy [/] boy [//] mother uh um"))
        self.assertEqual(metrics["participant_filler_markers"], 2)
        self.assertEqual(metrics["participant_repetition_markers"], 1)
        self.assertEqual(metrics["participant_retracing_markers"], 1)
        self.assertEqual(metrics["participant_filler_tokens"], 2)

    def test_no_participant_or_words_is_rejected(self):
        for text in ["*INV: hello", "*PAR: xxx (.) &-um"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                transcript_measurements(parse_chat(text))

    def test_alignment_excludes_other_speaker_overlap_invalid_and_untimed(self):
        turns = parse_chat(
            "*PAR: one \x150_1000\x15\n*INV: prompt \x15500_1500\x15\n"
            "*PAR: two words \x152000_4000\x15\n*PAR: no time\n"
            "*PAR: invalid \x154000_6000\x15\n*PAR: reverse \x154000_3000\x15"
        )
        windows, info = aligned_participant_windows(turns, 5)
        self.assertEqual(windows, [(2, 4)])
        self.assertEqual(info["other_speaker_overlap_turns"], 1)
        self.assertEqual(info["invalid_timestamp_turns"], 2)
        self.assertEqual(info["untimed_participant_turns"], 1)
        self.assertEqual(info["timed_participant_words_per_minute"], 60)

    def test_overlapping_participant_words_do_not_produce_rate(self):
        windows, info = aligned_participant_windows(parse_chat(
            "*PAR: one \x150_2000\x15\n*PAR: two \x151000_3000\x15"
        ), 3)
        self.assertEqual(windows, [(0, 3)])
        self.assertIsNone(info["timed_participant_words_per_minute"])

    def test_multi_bullet_turn_is_excluded(self):
        windows, info = aligned_participant_windows(parse_chat("*PAR: one \x150_1000\x15 two \x151000_2000\x15"), 3)
        self.assertEqual(windows, [])
        self.assertEqual(info["multiple_timestamp_turns"], 1)

    def test_adjacent_aligned_turn_boundaries_remain_separate(self):
        windows, info = aligned_participant_windows(parse_chat(
            "*PAR: one \x150_1000\x15\n*PAR: two \x151000_2000\x15"
        ), 2)
        self.assertEqual(windows, [(0, 1), (1, 2)])
        self.assertEqual(info["timed_participant_words_per_minute"], 60)

    def test_energy_and_internal_low_intervals_with_known_signal(self):
        signal = np.concatenate([np.zeros(250), np.ones(500) * .1, np.zeros(500), np.ones(500) * .1, np.zeros(250)])
        result = energy_measurements(signal, 1000, [(0, 2)])
        self.assertEqual(result["energy_window_seconds"], 2)
        self.assertEqual(result["low_energy_fraction"], .5)
        self.assertEqual(result["above_threshold_seconds"], 1)
        self.assertEqual(result["internal_low_energy_intervals"], 1)
        self.assertEqual(result["longest_internal_low_energy_seconds"], .5)
        self.assertEqual(result["low_energy_intervals_per_minute"], 30)

    def test_turn_boundaries_never_create_pause_intervals(self):
        result = energy_measurements(np.r_[np.ones(500) * .1, np.zeros(1000), np.ones(500) * .1], 1000,
                                     [(0, 1), (1, 2)])
        self.assertEqual(result["internal_low_energy_intervals"], 0)
        self.assertEqual(result["longest_internal_low_energy_seconds"], 0)

    def test_partial_frame_is_weighted_without_padding(self):
        result = energy_measurements(np.r_[np.ones(25) * .1, np.zeros(5)], 1000, [(0, .03)])
        self.assertAlmostEqual(result["low_energy_fraction"], 1 / 6)
        self.assertEqual(result["energy_window_seconds"], .03)

    def test_silence_missing_windows_and_invalid_threshold(self):
        silent = energy_measurements(np.zeros(1000), 1000, [(0, 1)])
        self.assertEqual(silent["low_energy_fraction"], 1)
        self.assertEqual(silent["internal_low_energy_intervals"], 0)
        self.assertIsNone(silent["participant_rms_dbfs"])
        self.assertIsNone(energy_measurements(np.zeros(1), 1000, [])["low_energy_fraction"])
        for threshold in [float("nan"), float("inf"), -130, 1]:
            with self.assertRaises(ValueError):
                energy_measurements(np.zeros(1), 1000, [], threshold_dbfs=threshold)

    def test_pcm_stereo_scale_and_truncated_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            wav(path, np.ones((8000, 2)) * .5)
            rate, signal, info = load_pcm_wav(path)
            self.assertEqual(rate, 8000)
            self.assertEqual(info["channels"], 2)
            self.assertAlmostEqual(float(signal.mean()), .5, places=3)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                load_pcm_wav(path)

    def test_unsigned_8_bit_silence_and_24_bit_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            for width, payload, expected in [(1, b"\x80" * 100, 0), (3, b"\x00\x00\x40" * 100, .5)]:
                with wave.open(str(path), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(width)
                    handle.setframerate(8000)
                    handle.writeframes(payload)
                _, signal, _ = load_pcm_wav(path)
                self.assertEqual(float(signal.mean()), expected)


class TrainingAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "train"
        for index, group in enumerate(["cc", "cd"]):
            audio = self.root / "Full_wave_enhanced_audio" / group
            text = self.root / "transcription" / group
            audio.mkdir(parents=True)
            text.mkdir(parents=True)
            subject = f"S{index}"
            (self.root / f"{group}_meta_data.txt").write_text(f"ID ; age; gender; mmse\n{subject}; 65; female; NA\n")
            signal = np.sin(np.arange(24000) * (.1 + index * .01)) * .1
            wav(audio / f"{subject}.wav", signal)
            (text / f"{subject}.cha").write_text(
                f"@Comment: PRIVATE HEADER {index}\n*INV: SECRET PROMPT\n"
                f"*PAR: boy takes cookies {'mother' if index else 'child'} . \x150_3000\x15\n"
            )

    def test_complete_cohort_is_one_row_per_person_and_private_report(self):
        rows, report = analyse_training(self.root, expected_per_class=1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(report["integrity_passed"])
        self.assertFalse(report["test_data_read"])
        self.assertFalse(report["classification_performed"])
        self.assertEqual(report["groups"]["control"]["measurements"]["participant_word_count"]["median"], 4)
        out = self.base / "reports"
        write_outputs(out, rows, report)
        aggregate = (out / "aggregate_report.json").read_text()
        for private in ["PRIVATE HEADER", "SECRET PROMPT", "S0", "S1", "boy takes", str(self.root)]:
            self.assertNotIn(private, aggregate)
        json.loads(aggregate)
        self.assertEqual((out / "participant_manifest.csv").stat().st_mode & 0o777, 0o600)
        self.assertEqual(out.stat().st_mode & 0o777, 0o700)
        with self.assertRaises(FileExistsError):
            write_outputs(out, rows, report)

    def test_test_partition_and_symlink_are_rejected(self):
        for path in [self.base / "test", self.base / "test" / "train"]:
            with self.assertRaises(ValueError):
                validate_training_root(path)
        (self.base / "alias").symlink_to(self.base / "test", target_is_directory=True)
        with self.assertRaises(ValueError):
            validate_training_root(self.base / "alias")

    def test_source_symlink_escape_rejected(self):
        audio = self.root / "Full_wave_enhanced_audio" / "cc" / "S0.wav"
        external = self.base / "outside.wav"
        audio.rename(external)
        audio.symlink_to(external)
        with self.assertRaises(ValueError):
            analyse_training(self.root, 1)

    def test_missing_modality_marks_integrity_failure(self):
        (self.root / "transcription" / "cc" / "S0.cha").unlink()
        rows, report = analyse_training(self.root, 1)
        self.assertFalse(report["integrity_passed"])
        self.assertEqual(report["failed"], 1)
        self.assertEqual(rows[0]["failure_reason"], "missing_modality")

    def test_unreadable_audio_is_recorded_without_exception_content(self):
        (self.root / "Full_wave_enhanced_audio" / "cc" / "S0.wav").write_bytes(b"PRIVATE BAD AUDIO")
        rows, report = analyse_training(self.root, 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(rows[0]["failure_reason"], "invalid_audio_or_transcript")
        self.assertNotIn("PRIVATE", json.dumps(report))

    def test_orphan_and_wrong_count_fail_integrity(self):
        path = self.root / "transcription" / "cc" / "orphan.cha"
        path.write_text("*PAR: extra")
        _, report = analyse_training(self.root, 1)
        self.assertFalse(report["integrity_passed"])
        self.assertEqual(report["integrity"]["control"]["orphan_transcripts"], 1)
        path.unlink()
        _, report = analyse_training(self.root)  # official count is 54/class
        self.assertFalse(report["integrity_passed"])

    def test_duplicate_ids_and_cross_class_identity_fail(self):
        path = self.root / "cc_meta_data.txt"
        path.write_text(path.read_text() + "S0;65;female;29\n")
        with self.assertRaises(ValueError):
            analyse_training(self.root, 1)
        path.write_text("ID;age;gender;mmse\nS1;65;female;29\n")
        with self.assertRaises(ValueError):
            analyse_training(self.root, 1)

    def test_duplicate_audio_fails_integrity(self):
        first = self.root / "Full_wave_enhanced_audio" / "cc" / "S0.wav"
        second = self.root / "Full_wave_enhanced_audio" / "cd" / "S1.wav"
        second.write_bytes(first.read_bytes())
        _, report = analyse_training(self.root, 1)
        self.assertFalse(report["integrity_passed"])
        self.assertEqual(report["duplicate_audio_files"], 1)

    def test_no_aligned_windows_fails_instead_of_using_interviewer(self):
        path = self.root / "transcription" / "cc" / "S0.cha"
        path.write_text("*PAR: boy takes cookies\n*INV: prompt \x150_3000\x15")
        rows, report = analyse_training(self.root, 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(rows[0]["failure_reason"], "no_valid_participant_audio_windows")

    def test_outputs_cannot_go_in_source_tree(self):
        rows, report = analyse_training(self.root, 1)
        from ml.voice.adress_feasibility import PROJECT_ROOT
        with self.assertRaises(ValueError):
            write_outputs(PROJECT_ROOT / "docs" / "private-voice-results", rows, report)


if __name__ == "__main__":
    unittest.main()
