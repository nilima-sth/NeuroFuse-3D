"""Binary labels, assessment timing and five-way subject isolation."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mri.binary.protocol import binary_labels, build_cohort, external_workspace, load_config, partition_plan
from mri.fusion.clinical import ALL_CLINICAL_FEATURES, COGNITIVE_RENAME

ROOT = Path(__file__).resolve().parents[2]


class BinaryProtocolTests(unittest.TestCase):
    def config(self):
        return load_config(ROOT / "configs/mri_binary.yaml")

    def test_cdr_half_is_positive_and_unsupported_values_are_rejected(self):
        np.testing.assert_array_equal(binary_labels([0, .5, 1, 2, 3]), [0, 1, 1, 1, 1])
        for invalid in ([np.nan], [np.inf], [.25], [-1], [], [[0, 1]]):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                binary_labels(invalid)

    def test_declared_config_keeps_random_initialization_and_validation_f1(self):
        config = self.config()
        self.assertEqual(config["target"]["expected_class_counts"], [443, 358])
        self.assertEqual(config["cnn"]["num_classes"], 2)
        self.assertEqual(config["evaluation"]["threshold_objective"], "f1")
        with tempfile.TemporaryDirectory() as directory:
            bad = copy.deepcopy(config)
            bad["cnn"]["initialization"] = "pretrained"
            path = Path(directory) / "config.yaml"
            path.write_text(yaml.safe_dump(bad))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_all_partition_roles_are_disjoint_and_every_repeat_covers_each_subject(self):
        frame = pd.DataFrame(dict(oasis_id=[f"p{i}" for i in range(120)],
                                  relative_path=[f"s/{i}.nii.gz" for i in range(120)],
                                  target_class=[0, 1] * 60))
        stages = partition_plan(frame, self.config())
        self.assertEqual(len(stages), 16)
        self.assertEqual(sum(len(s["jobs"]) for s in stages), 48)
        self.assertEqual(stages, partition_plan(frame, self.config()))
        for repeat in range(3):
            held = [i for stage in stages if stage["name"].startswith(f"repeat_{repeat}_") for i in stage["held"]]
            self.assertEqual(sorted(held), list(range(120)))
        for stage in stages:
            self.assertEqual(sorted(i for job in stage["jobs"] for i in job["oof"]), sorted(stage["meta"]))
            for job in stage["jobs"]:
                groups = [set(job[key]) for key in ("train", "checkpoint", "oof")]
                groups += [set(stage["validation"]), set(stage["held"])]
                self.assertEqual(set.union(*groups), set(range(120)))
                self.assertTrue(all(not groups[a] & groups[b] for a in range(5) for b in range(a+1, 5)))
        with self.assertRaises(ValueError):
            partition_plan(pd.concat([frame, frame.iloc[:1]]), self.config())

    def test_workspace_rejects_repository_paths_and_symlink_shortcuts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            root.mkdir()
            with self.assertRaises(ValueError):
                external_workspace(root / "results", root)
            link = Path(directory) / "shortcut"
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                external_workspace(link / "results", root)
            self.assertEqual(external_workspace(Path(directory)/"private", root), Path(directory)/"private")

    def test_clinical_cutoff_recovers_available_visit_and_excludes_later_visit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config()
            config["target"].update(expected_subjects=6, expected_class_counts=[1, 5])
            data = config["data"]
            for key in ("original_split", "mri_manifest", "clinical_manifest", "cdr", "cognitive", "diagnoses"):
                data[key] = key + ".csv"
            split, mri, clinical, cdr, cognitive, diagnosis = [], [], [], [], [], []
            for index, value in enumerate([0, .5, 1, 2, 3, .5]):
                subject, relative = f"p{index}", f"scans/{index}.nii.gz"
                path = root / data["processed_dir"] / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                keys = dict(oasis_id=subject, relative_path=relative)
                split.append(dict(**keys, split=["train", "validation", "test"][index % 3]))
                mri.append(dict(**keys, cdr_total=value, cdr_session_label="reference", cdr_days_to_visit=100, scan_days_to_visit=150))
                clinical.append(dict(**keys, **{f:27 if f == "mmse" else 1 for f in ALL_CLINICAL_FEATURES}))
                cdr.append({"OASISID":subject, "OASIS_session_label":"reference", "CDRTOT":value,
                            "MMSE":27, "days_to_visit":100, "age at visit":1})
                for day, score in [(90, 2), (130, 4), (160, 9)]:
                    cognitive.append(dict(OASISID=subject, days_to_visit=day, **{f:score for f in COGNITIVE_RENAME}))
                diagnosis.append(dict(OASISID=subject, days_to_visit=140, DEP=0))
            for key, rows in (("original_split", split), ("mri_manifest", mri), ("clinical_manifest", clinical),
                              ("cdr", cdr), ("cognitive", cognitive), ("diagnoses", diagnosis)):
                pd.DataFrame(rows).to_csv(root / data[key], index=False)
            frame, trace = build_cohort(root, config)
            self.assertEqual(frame.target_class.tolist(), [0, 1, 1, 1, 1, 1])
            self.assertTrue(frame.animal_fluency.eq(4).all())
            self.assertTrue(frame.mmse.eq(27).all())
            self.assertTrue(frame.prediction_day.eq(150).all())
            self.assertTrue(frame.cognitive_source_day.eq(130).all())
            self.assertTrue((trace.source_day <= trace.prediction_day).all())
            cdr[0]["MMSE"] = 20
            pd.DataFrame(cdr).to_csv(root/data["cdr"], index=False)
            with self.assertRaisesRegex(ValueError, "source visit"):
                build_cohort(root, config)
