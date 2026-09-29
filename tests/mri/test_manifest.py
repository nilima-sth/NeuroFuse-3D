"""Synthetic unit tests for Phase 1A temporal MRI-to-CDR matching."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.dataset.manifest import DatasetConfig, MANIFEST_COLUMNS, build_manifest, parse_mri_filename


class ManifestTests(unittest.TestCase):
    def make_config(self, directory: Path, rows: list[dict]) -> DatasetConfig:
        raw_dir = directory / "raw"
        raw_dir.mkdir()
        cdr_path = directory / "cdr.csv"
        pd.DataFrame(
            rows,
            columns=["OASISID", "OASIS_session_label", "days_to_visit", "CDRTOT"],
        ).to_csv(cdr_path, index=False)
        return DatasetConfig(
            raw_mri_dir=raw_dir,
            cdr_csv=cdr_path,
            manifest_output=directory / "manifest.csv",
            report_output=directory / "report.json",
            temporal_window_days=180,
        )

    @staticmethod
    def cdr(subject: str, days: int | str, total: float | str, session: str = "visit") -> dict:
        return {
            "OASISID": subject,
            "OASIS_session_label": session,
            "days_to_visit": days,
            "CDRTOT": total,
        }

    def build_one(self, filename: str, rows: list[dict], folder: str = "source"):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        config = self.make_config(directory, rows)
        scan_dir = config.raw_mri_dir / folder
        scan_dir.mkdir()
        (scan_dir / filename).touch()
        manifest, report = build_manifest(config)
        return manifest.iloc[0].to_dict(), report, config

    def test_parses_nii_filename(self):
        parsed = parse_mri_filename("OAS30001_MR_d4467.nii")
        self.assertEqual(parsed["oasis_id"], "OAS30001")
        self.assertEqual(parsed["scan_days_to_visit"], 4467)

    def test_parses_nii_gz_filename(self):
        parsed = parse_mri_filename("OAS30001_MR_d4467.nii.gz")
        self.assertEqual(parsed["oasis_id"], "OAS30001")
        self.assertEqual(parsed["scan_days_to_visit"], 4467)

    def test_invalid_filename_is_preserved_as_parse_failure(self):
        row, _, _ = self.build_one("unparseable.nii.gz", [])
        self.assertEqual(row["match_status"], "parse_failed")
        self.assertFalse(row["eligible_for_training"])

    def test_exact_and_nearest_matches(self):
        exact, _, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS30001", 100, 0)])
        nearest, _, _ = self.build_one(
            "OAS30001_MR_d100.nii.gz",
            [self.cdr("OAS30001", 80, 0), self.cdr("OAS30001", 130, 1)],
        )
        self.assertEqual(exact["time_delta_days"], 0.0)
        self.assertEqual(nearest["cdr_days_to_visit"], 80.0)

    def test_temporal_window_boundaries(self):
        accepted, _, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS30001", 280, 0)])
        rejected, _, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS30001", 281, 0)])
        self.assertEqual(accepted["match_status"], "matched")
        self.assertEqual(rejected["match_status"], "outside_window")

    def test_no_subject_and_missing_cdr_total(self):
        no_subject, _, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS39999", 100, 0)])
        invalid, report, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS30001", 100, "")])
        self.assertEqual(no_subject["match_status"], "no_subject_cdr")
        self.assertEqual(invalid["match_status"], "no_valid_cdr")
        self.assertEqual(report["invalid_cdr_records"], 1)

    def test_target_mapping(self):
        cases = [
            (0, 0, "Non-Demented"),
            (0.5, 1, "Early Impairment"),
            (1, 2, "Dementia"),
            (2, 2, "Dementia"),
            (3, 2, "Dementia"),
        ]
        for cdr_total, target_class, target_label in cases:
            with self.subTest(cdr_total=cdr_total):
                row, _, _ = self.build_one("OAS30001_MR_d100.nii.gz", [self.cdr("OAS30001", 100, cdr_total)])
                self.assertEqual(row["target_class"], target_class)
                self.assertEqual(row["target_label"], target_label)

    def test_temporal_ties(self):
        same_target, _, _ = self.build_one(
            "OAS30001_MR_d100.nii.gz",
            [self.cdr("OAS30001", 90, 0), self.cdr("OAS30001", 110, 0)],
        )
        ambiguous, _, _ = self.build_one(
            "OAS30001_MR_d100.nii.gz",
            [self.cdr("OAS30001", 90, 0), self.cdr("OAS30001", 110, 0.5)],
        )
        self.assertTrue(same_target["temporal_tie"])
        self.assertEqual(same_target["match_status"], "matched")
        self.assertTrue(ambiguous["temporal_tie"])
        self.assertEqual(ambiguous["match_status"], "ambiguous_tie")
        self.assertFalse(ambiguous["eligible_for_training"])

    def test_manifest_columns_and_folder_does_not_override_target(self):
        row, _, config = self.build_one(
            "OAS30001_MR_d100.nii.gz",
            [self.cdr("OAS30001", 100, 1)],
            folder="Non_Demented",
        )
        output = pd.read_csv(config.manifest_output)
        self.assertEqual(list(output.columns), MANIFEST_COLUMNS)
        self.assertEqual(row["source_folder"], "Non_Demented")
        self.assertEqual(row["target_class"], 2)


if __name__ == "__main__":
    unittest.main()
