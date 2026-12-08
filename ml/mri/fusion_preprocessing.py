"""Use verified research outputs or run the same research preprocessing for raw uploads."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np

from ml.mri.fusion_contract import PREPROCESSING_FINGERPRINT
from ml.mri.research_inference import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


def _scan_key(name):
    name = Path(name).name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return ""


def _verified_reference(source, *, original_filename, processed_dir, split_manifest, demo_fixture):
    from mri.preprocessing.pipeline import PreprocessingConfig, _validate_final_nifti, metadata_path_for

    root = Path(processed_dir).resolve()
    if not Path(split_manifest).is_file():
        return None
    key = _scan_key(original_filename or source.name)
    with Path(split_manifest).open() as f:
        candidates = [Path(r["relative_path"]) for r in csv.DictReader(f) if _scan_key(r["relative_path"]) == key]
    if len(candidates) != 1:
        return None
    relative = candidates[0]
    candidate = (root / relative).resolve()
    candidate.relative_to(root)
    if not candidate.is_file():
        return None
    same_content = file_sha256(source) == file_sha256(candidate)
    if not same_content and not demo_fixture:
        return None
    sidecar = metadata_path_for(relative, root)
    if not sidecar.is_file():
        raise ValueError("Matching research scan has no preprocessing provenance.")
    meta = json.loads(sidecar.read_text())
    if (meta.get("pipeline_version") != "phase1b-manifest-v2-bbox-crop"
            or meta.get("configuration_fingerprint") != PREPROCESSING_FINGERPRINT
            or meta.get("qc_status") not in {"PASS", "WARNING"}
            or meta.get("mask_retention", {}).get("removed_mask_voxel_count") != 0):
        raise ValueError("Matching research scan failed preprocessing provenance or brain-retention QC.")
    config = PreprocessingConfig(raw_mri_dir=root, manifest_path=Path(split_manifest), output_dir=root,
                                 intermediate_dir=root, hdbet_device="cuda")
    _validate_final_nifti(candidate, config)
    # The uploaded bytes are used when identical. A trusted legacy demo is resolved
    # to its existing 128-cube counterpart; it is never padded/resized from 96.
    return (source if same_content else candidate), {
        "preprocessing": "verified-research-128", "qc_status": meta["qc_status"],
        "qc_reasons": meta.get("qc_reasons", []), "configuration_fingerprint": PREPROCESSING_FINGERPRINT,
        "mask_retention": meta["mask_retention"], "source_sha256": file_sha256(source),
        "prepared_sha256": file_sha256(candidate), "matched_research_scan": relative.name,
        "replaced_legacy_demo_with_matching_128": not same_content,
    }


def prepare_fusion_scan(nii_path, *, processed_dir, split_manifest, work_dir,
                        preprocessing_python, original_filename="", demo_fixture=False):
    source = Path(nii_path).resolve()
    if not source.is_file():
        raise FileNotFoundError("MRI scan is unavailable.")
    reference = _verified_reference(source, original_filename=original_filename,
                                    processed_dir=processed_dir, split_manifest=split_manifest,
                                    demo_fixture=demo_fixture)
    if reference:
        return reference
    if demo_fixture:
        raise ValueError("This demo has no verified 128³ counterpart. Choose a prepared 128³ scan or upload a raw scan.")
    image = nib.load(str(source))
    if image.ndim != 3:
        raise ValueError("Fusion Model requires one 3D T1 MRI scan.")
    # Avoid applying skull stripping/N4 a second time to an unidentified normalized crop.
    if image.shape in {(96, 96, 96), (128, 128, 128)}:
        data = np.asarray(image.dataobj, dtype=np.float32)
        fg = data[data != 0]
        if fg.size and np.isfinite(fg).all() and abs(float(fg.mean())) <= .05 and abs(float(fg.std())-1) <= .05:
            raise ValueError("This normalized crop has no verified research provenance. Upload its original raw scan or the matching NeuroFuse-prepared 128³ file.")
    digest = file_sha256(source)
    destination = Path(work_dir).resolve() / digest
    destination.mkdir(parents=True, exist_ok=True)
    # Resolving a venv interpreter symlink would bypass its environment.
    python = Path(preprocessing_python).absolute()
    if not python.is_file():
        raise RuntimeError("Configure MRI_FUSION_PREPROCESS_PYTHON with the research preprocessing environment.")
    env = os.environ.copy()
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")])
    subprocess.run([str(python), "-B", "-m", "ml.mri.fusion_preprocessing", "--source", str(source),
                    "--destination", str(destination)], cwd=REPO_ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL, timeout=600)
    report = json.loads((destination / "result.json").read_text())
    if report.get("status") not in {"success", "skipped"} or report.get("qc", {}).get("qc_status") not in {"PASS", "WARNING"}:
        raise ValueError("MRI preprocessing/QC failed: " + report.get("failure_reason", "unacceptable scan"))
    prepared = Path(report["output_file"]).resolve()
    prepared.relative_to(destination)
    return prepared, {"preprocessing": "research-128-raw", "qc_status": report["qc"]["qc_status"],
                      "qc_reasons": report["qc"].get("qc_reasons", []), "mask_retention": report["mask_retention"],
                      "configuration_fingerprint": report["configuration_fingerprint"],
                      "source_sha256": digest, "prepared_sha256": file_sha256(prepared)}


def main():
    from mri.preprocessing.pipeline import PreprocessingConfig, process_scan
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    config = PreprocessingConfig(raw_mri_dir=args.source.parent, manifest_path=args.destination / "unused.csv",
                                 output_dir=args.destination / "prepared", intermediate_dir=args.destination / "intermediate",
                                 hdbet_device="cuda" if torch.cuda.is_available() else "cpu")
    report = process_scan(Path(args.source.name), config)
    report["configuration_fingerprint"] = config.fingerprint()
    (args.destination / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
