"""Which CSV feeds clinical auto-fill. Synthetic temporary folders only: no private files, no .env."""

import tempfile
from pathlib import Path

from django.test import SimpleTestCase

from ml.artifacts import REPO_ROOT
from mindful_curator.settings.base import resolve_clinical_csv_path

RESEARCH_MANIFEST = "data/processed/fusion/mri_clinical_fusion_manifest.csv"
LOCAL_SETTINGS = REPO_ROOT / "django_app/mindful_curator/settings/local.py"


class ClinicalCsvPathOrderTests(SimpleTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_default_is_the_local_research_manifest(self):
        self.assertEqual(resolve_clinical_csv_path("", self.root), self.root / RESEARCH_MANIFEST)

    def test_root_aligned_csv_is_used_when_the_file_exists(self):
        (self.root / "aligned_clinical_features.csv").write_text("filename\n")
        self.assertEqual(resolve_clinical_csv_path("", self.root), self.root / "aligned_clinical_features.csv")

    def test_explicit_path_wins_over_every_fallback(self):
        (self.root / "aligned_clinical_features.csv").write_text("filename\n")
        private = self.root / "private" / "cohort.csv"
        self.assertEqual(resolve_clinical_csv_path(str(private), self.root), private)

    def test_blank_or_whitespace_value_counts_as_unset(self):
        for blank in ("", "   ", None):
            self.assertEqual(resolve_clinical_csv_path(blank, self.root), self.root / RESEARCH_MANIFEST)

    def test_explicit_path_is_trimmed(self):
        self.assertEqual(resolve_clinical_csv_path("  /srv/private.csv  ", self.root), Path("/srv/private.csv"))


class LocalSettingsTests(SimpleTestCase):
    def test_local_settings_do_not_depend_on_the_old_model_symlink(self):
        source = LOCAL_SETTINGS.read_text(encoding="utf-8")
        self.assertNotIn("final_models", source)
        self.assertNotIn("cohort.csv", source)
