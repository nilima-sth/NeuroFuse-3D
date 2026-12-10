"""Scratch model construction and exact epoch-boundary resume on a tiny CPU model."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import nibabel as nib
import pandas as pd
import torch

from mri.binary import cnn


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool3d(1)
        self.fc = torch.nn.Linear(1, 2)

    def forward(self, images):
        return self.fc(self.pool(images).flatten(1))


class Batches(list):
    def __init__(self, count):
        super().__init__([dict(image=torch.full((1, 1, 4, 4, 4), float(i % 2)),
                              target=torch.tensor([i % 2])) for i in range(count)])
        self.dataset = SimpleNamespace(transform=SimpleNamespace(set_random_state=lambda **kwargs: None))


class BinaryCNNTests(unittest.TestCase):
    def test_amp_overflow_skips_update_and_recovers(self):
        model = TinyClassifier()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=8.)
        calls = 0
        def overflow_once(gradient):
            nonlocal calls
            calls += 1
            return torch.full_like(gradient, float("inf")) if calls == 1 else gradient
        model.fc.weight.register_hook(overflow_once)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            metrics = cnn.train_epoch(model, Batches(4), optimizer, scaler, torch.device("cpu"), 2)
        self.assertEqual(step.call_count, 1)
        self.assertEqual(metrics["optimizer_steps"], 1)
        self.assertEqual(metrics["skipped_amp_steps"], 1)
        self.assertEqual(scaler.get_scale(), 4.)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_full_precision_nonfinite_gradients_still_fail(self):
        model = TinyClassifier()
        model.fc.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with self.assertRaisesRegex(RuntimeError, "Non-finite training gradients"):
            cnn.train_epoch(model, Batches(2), optimizer, scaler, torch.device("cpu"), 2)

    def test_loader_accepts_paths_restored_from_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root/"processed"
            processed.mkdir()
            (processed/"preprocessing_report.json").write_text(json.dumps(dict(exclusions=[])))
            volume = np.zeros((128, 128, 128), dtype=np.float32)
            volume[64, 64, 64] = 1
            nib.save(nib.Nifti1Image(volume, np.diag([1.5, 1.5, 1.5, 1.])), processed/"scan.nii.gz")
            manifest = root/"validation.csv"
            pd.DataFrame([dict(oasis_id="synthetic", relative_path="scan.nii.gz", target_class=0,
                               target_label="Non-impaired", split="validation")]).to_csv(manifest, index=False)
            restored = json.loads(json.dumps(dict(manifest=str(manifest), processed_dir=str(processed))))
            batches = cnn.loader(restored["manifest"], restored["processed_dir"], "validation")
            batch = next(iter(batches))
            self.assertEqual(tuple(batch["image"].shape), (1, 1, 128, 128, 128))
            self.assertEqual(batches.dataset.processed_dir, processed)

    def test_network_factory_explicitly_disables_pretrained_weights(self):
        with patch.object(cnn, "resnet34") as factory:
            cnn.scratch_model()
            factory.assert_called_once_with(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=2)

    def test_training_resumes_exactly_from_the_last_completed_epoch(self):
        job = dict(name="test_job", seed=42, train=[0, 1], checkpoint=[2, 3], oof=[4, 5])
        config = dict(max_epochs=2, patience=5, learning_rate=.01, weight_decay=.0001,
                      num_workers=0, accumulation_steps=2)
        protocol = dict(config=dict(cnn=config), processed_dir="unused")
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory)/name for name in ("resumed", "continuous")]
            for root in roots:
                path = root / "jobs/test_job"
                path.mkdir(parents=True)
                pd.DataFrame(dict(oasis_id=["a", "b"], relative_path=["a.nii.gz", "b.nii.gz"],
                                  target_class=[0, 1], role=["oof", "oof"])).to_csv(path/"predict.csv", index=False)
                (path/"fit.csv").write_text("synthetic configuration identity\n")
            def batches(manifest, processed, split, **kwargs):
                return Batches(4 if split == "train" else 2)
            original_write = cnn.write_json
            interrupted = False
            def interrupt_after_resume_is_saved(path, payload):
                nonlocal interrupted
                if path.name == "history.json" and not interrupted:
                    interrupted = True
                    raise RuntimeError("interrupted after epoch checkpoint")
                original_write(path, payload)
            with patch.object(cnn, "scratch_model", TinyClassifier), patch.object(cnn, "loader", batches):
                with patch.object(cnn, "write_json", interrupt_after_resume_is_saved):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        cnn.train_job(roots[0], job, protocol, device_name="cpu")
                self.assertTrue((roots[0]/"jobs/test_job/last.pt").is_file())
                result = cnn.train_job(roots[0], job, protocol, device_name="cpu")
                reference = cnn.train_job(roots[1], job, protocol, device_name="cpu")
            self.assertTrue(result["trained_from_scratch"])
            self.assertEqual(result["selected_epoch"], reference["selected_epoch"])
            self.assertFalse((roots[0]/"jobs/test_job/last.pt").exists())
            a = pd.read_csv(roots[0]/"jobs/test_job/probabilities.csv")
            b = pd.read_csv(roots[1]/"jobs/test_job/probabilities.csv")
            np.testing.assert_array_equal(a.probability, b.probability)
            history = json.loads((roots[0]/"jobs/test_job/history.json").read_text())
            self.assertEqual([row["epoch"] for row in history], [1, 2])
