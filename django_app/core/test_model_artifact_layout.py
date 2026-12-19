"""Checks that the application finds its model bundle and keeps its integrity safeguards.

Synthetic only: no scans, patient data or the locked external test set are used.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from django.conf import settings
from django.test import SimpleTestCase

from ml.artifacts import REPO_ROOT, load_manifest
from ml.mri import binary_fusion

BUNDLE = Path(settings.MRI_BINARY_ARTIFACT_DIR)
LOADED_FILES = ("model.json", "thresholds.json", "preprocessor.json", "fusion.ubj", "cnn_0.pt", "cnn_1.pt", "cnn_2.pt")


class ArtifactConfigurationTests(SimpleTestCase):
    def test_default_bundle_location_is_project_owned_and_relative(self):
        override = settings.MRI_BINARY_ARTIFACT_DIR
        if Path(override) != REPO_ROOT / "models/artifacts/binary_v1":
            self.skipTest("MRI_BINARY_ARTIFACT_DIR is overridden in this environment")
        self.assertEqual(Path(override), REPO_ROOT / "models" / "artifacts" / "binary_v1")

    def test_tracked_configuration_has_no_machine_specific_paths(self):
        for relative in ("configs/model_manifest.json", "django_app/.env.example",
                         "django_app/mindful_curator/settings/base.py"):
            text = (REPO_ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn(".codex", text, relative)
            self.assertNotIn("/home/", text, relative)

    def test_manifest_registers_every_file_the_application_loads(self):
        registered = load_manifest()["artifacts"]
        for name in LOADED_FILES:
            self.assertIn(f"models/artifacts/binary_v1/{name}", registered)


@unittest.skipUnless((BUNDLE / "model.json").is_file(), "frozen binary bundle is not installed here")
class FrozenBundleTests(SimpleTestCase):
    def test_every_expected_file_exists(self):
        for name in LOADED_FILES:
            self.assertTrue((BUNDLE / name).is_file(), name)

    def test_bundle_loads_with_frozen_contract(self):
        manifest, _, _ = binary_fusion.load_bundle(BUNDLE)
        self.assertEqual(manifest["class_names"], ["Non-impaired", "Impaired"])
        self.assertAlmostEqual(manifest["thresholds"]["fusion"], 0.40094223618507385)

    def test_modified_threshold_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for name in ("model.json", "thresholds.json", "preprocessor.json", "fusion.ubj"):
                shutil.copy(BUNDLE / name, copy / name)
            thresholds = json.loads((copy / "thresholds.json").read_text())
            (copy / "thresholds.json").write_text(json.dumps(thresholds) + " ")
            with self.assertRaises(RuntimeError):
                binary_fusion.load_bundle(copy)
