"""Synthetic tests for manifest-driven Phase 1B preprocessing helpers."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.preprocessing import pipeline
from mri.preprocessing.pipeline import (
    PreprocessingConfig,
    compute_mask_bounding_box_center,
    compute_foreground_centroid,
    foreground_centered_crop_and_pad,
    inspect_mask_retention,
    inspect_volume,
    load_and_canonicalize,
    load_eligible_manifest_records,
    metadata_path_for,
    prepare_hdbet_batch,
    process_dataset,
    process_scan,
    resample_binary_mask_to_reference,
    run_hdbet,
    run_hdbet_batch,
    scale_intensity_and_normalize,
)
from preprocess_mri import load_config


def make_config(tmp_path: Path) -> PreprocessingConfig:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    return PreprocessingConfig(
        raw_mri_dir=raw_dir,
        manifest_path=tmp_path / "manifest.csv",
        output_dir=tmp_path / "processed",
        intermediate_dir=tmp_path / "intermediate",
    )


def write_manifest(config: PreprocessingConfig, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(config.manifest_path, index=False)


def write_valid_hdbet_pair(config: PreprocessingConfig, relative: Path) -> None:
    paths = pipeline._scan_paths(relative, config)
    paths["brain_file"].parent.mkdir(parents=True, exist_ok=True)
    brain = np.ones((8, 8, 8), dtype=np.float32)
    mask = np.ones((8, 8, 8), dtype=np.uint8)
    affine = np.eye(4)
    nib.save(nib.Nifti1Image(brain, affine), paths["brain_file"])
    nib.save(nib.Nifti1Image(mask, affine), paths["brain_mask_file"])


def test_manifest_selects_only_eligible_records_and_excludes_ineligible(tmp_path: Path):
    config = make_config(tmp_path)
    write_manifest(config, [
        {"relative_path": "folder/OAS30001_MR_d0000.nii.gz", "eligible_for_training": True},
        {"relative_path": "folder/OAS30002_MR_d0000.nii.gz", "eligible_for_training": False},
    ])
    assert load_eligible_manifest_records(config.manifest_path) == [Path("folder/OAS30001_MR_d0000.nii.gz")]


def test_zero_eligible_manifest_fails_clearly(tmp_path: Path):
    config = make_config(tmp_path)
    write_manifest(config, [{"relative_path": "folder/scan.nii.gz", "eligible_for_training": False}])
    with pytest.raises(ValueError, match="zero eligible"):
        load_eligible_manifest_records(config.manifest_path)


def test_missing_manifest_selected_mri_is_detected(tmp_path: Path):
    config = make_config(tmp_path)
    result = process_scan(Path("folder/OAS30001_MR_d0000.nii.gz"), config)
    assert result["status"] == "failed"
    assert result["failure_reason"] == "missing_manifest_selected_raw_mri"


def test_canonicalization_helper_writes_ras_nifti(tmp_path: Path):
    source = tmp_path / "source.nii.gz"
    destination = tmp_path / "canonical.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 5, 6), dtype=np.float32), np.diag([-2, 2, 2, 1])), source)
    load_and_canonicalize(source, destination)
    assert nib.aff2axcodes(nib.load(destination).affine) == ("R", "A", "S")


def test_crop_pad_returns_target_shape_and_empty_foreground_is_rejected():
    volume = np.zeros((160, 150, 140), dtype=np.float32)
    volume[40:80, 30:70, 20:60] = 2
    cropped = foreground_centered_crop_and_pad(volume, compute_foreground_centroid(volume), (128, 128, 128))
    assert cropped.shape == (128, 128, 128)
    with pytest.raises(ValueError, match="Empty foreground"):
        compute_foreground_centroid(np.zeros((3, 3, 3), dtype=np.float32))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_non_finite_output_fails_qc(tmp_path: Path, bad_value: float):
    config = make_config(tmp_path)
    volume = np.ones((128, 128, 128), dtype=np.float32)
    volume[10, 10, 10] = bad_value
    assert inspect_volume(volume, spacing=(1.5, 1.5, 1.5), config=config)["qc_status"] == "FAIL"


def test_zero_variance_and_wrong_shape_fail_qc(tmp_path: Path):
    config = make_config(tmp_path)
    zero_variance = np.zeros((128, 128, 128), dtype=np.float32)
    zero_variance[30:60, 30:60, 30:60] = 1
    assert inspect_volume(zero_variance, spacing=(1.5, 1.5, 1.5), config=config)["qc_status"] == "FAIL"
    assert inspect_volume(np.ones((127, 128, 128), dtype=np.float32), spacing=(1.5, 1.5, 1.5), config=config)["qc_status"] == "FAIL"


def test_normalization_is_finite_with_nonzero_mean_zero_and_std_one(tmp_path: Path):
    config = make_config(tmp_path)
    rng = np.random.default_rng(7)
    volume = np.zeros((128, 128, 128), dtype=np.float32)
    volume[35:90, 35:90, 35:90] = rng.uniform(1, 100, size=(55, 55, 55))
    normalized = scale_intensity_and_normalize(volume, lower_percentile=0.5, upper_percentile=99.5)
    values = normalized[normalized != 0]
    assert np.isfinite(normalized).all()
    assert abs(float(values.mean())) < 0.05
    assert abs(float(values.std()) - 1.0) < 0.05
    assert inspect_volume(normalized, spacing=(1.5, 1.5, 1.5), config=config)["qc_status"] == "PASS"


def test_boundary_touch_is_warning_not_fail(tmp_path: Path):
    config = make_config(tmp_path)
    rng = np.random.default_rng(9)
    volume = rng.normal(size=(128, 128, 128)).astype(np.float32)
    qc = inspect_volume(volume, spacing=(1.5, 1.5, 1.5), config=config)
    assert qc["qc_status"] == "WARNING"
    assert qc["boundary_ok"] is False
    assert "foreground_touches_crop_boundary" in qc["qc_reasons"]


def test_mask_bbox_centre_and_asymmetric_placement_preserve_the_complete_mask():
    mask = np.zeros((160, 160, 160), dtype=bool)
    mask[20:40, 20:144, 30:50] = True
    bbox_center = compute_mask_bounding_box_center(mask)
    assert bbox_center.tolist() == [29.5, 81.5, 39.5]
    intensity_centred = foreground_centered_crop_and_pad(mask, np.array([30, 76, 40]), (128, 128, 128)).astype(bool)
    bbox_centred = foreground_centered_crop_and_pad(mask, bbox_center, (128, 128, 128)).astype(bool)
    assert inspect_mask_retention(mask, intensity_centred, boundary_warning_margin=2)["removed_mask_voxel_count"] > 0
    retained = inspect_mask_retention(mask, bbox_centred, boundary_warning_margin=2)
    assert retained["removed_mask_voxel_count"] == 0


def test_resampled_mask_is_binary_and_uses_nearest_neighbour():
    source = sitk.Image([2, 2, 2], sitk.sitkUInt8)
    source.SetSpacing((2.0, 2.0, 2.0))
    source.SetPixel((0, 0, 0), 1)
    reference = sitk.Image([4, 4, 4], sitk.sitkFloat32)
    reference.SetSpacing((1.0, 1.0, 1.0))
    result = resample_binary_mask_to_reference(source, reference)
    values = np.unique(sitk.GetArrayFromImage(result))
    assert set(values.tolist()).issubset({0, 1})
    assert result.GetSize() == reference.GetSize()


def test_mask_retention_qc_pass_warning_and_fail_are_strict():
    safe = np.zeros((128, 128, 128), dtype=bool)
    safe[10:118, 10:118, 10:118] = True
    near = np.zeros((128, 128, 128), dtype=bool)
    near[2:126, 10:118, 10:118] = True
    clipped = safe.copy()
    clipped[117, 10:118, 10:118] = False
    assert inspect_mask_retention(safe, safe, boundary_warning_margin=2)["mask_retention_qc_status"] == "PASS"
    assert inspect_mask_retention(near, near, boundary_warning_margin=2)["mask_retention_qc_status"] == "WARNING"
    assert inspect_mask_retention(safe, clipped, boundary_warning_margin=2)["mask_retention_qc_status"] == "FAIL"


def test_mask_loss_makes_volume_qc_fail(tmp_path: Path):
    config = make_config(tmp_path)
    rng = np.random.default_rng(11)
    volume = np.zeros((128, 128, 128), dtype=np.float32)
    volume[20:108, 20:108, 20:108] = rng.normal(size=(88, 88, 88))
    retention = {
        "mask_retention_qc_status": "FAIL", "mask_retention_qc_reason": "mask_foreground_clipped",
    }
    qc = inspect_volume(volume, spacing=(1.5, 1.5, 1.5), config=config, mask_retention=retention)
    assert qc["qc_status"] == "FAIL"
    assert "mask_foreground_clipped" in qc["qc_reasons"]


def test_hdbet_command_is_mocked_and_uses_device_mask_and_tta_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    canonical = tmp_path / "canonical.nii.gz"
    brain = tmp_path / "brain.nii.gz"
    canonical.touch()
    captured: dict[str, list[str]] = {}

    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")

    def fake_run(command, **_kwargs):
        captured["command"] = command
        brain.touch()
        brain.with_name("brain_bet.nii.gz").touch()

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    result_brain, result_mask = run_hdbet(canonical, brain, device="cpu", disable_tta=True)
    assert result_brain == brain and result_mask.name == "brain_bet.nii.gz"
    assert "-device" in captured["command"] and "cpu" in captured["command"]
    assert "--save_bet_mask" in captured["command"] and "--disable_tta" in captured["command"]


def test_hdbet_batch_command_uses_one_folder_invocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "one.nii.gz").touch()
    captured: dict[str, list[str]] = {}
    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_kwargs: captured.setdefault("command", command))
    run_hdbet_batch(input_dir, output_dir, device="cuda", disable_tta=True)
    assert captured["command"] == [
        "hd-bet", "-i", str(input_dir), "-o", str(output_dir), "-device", "cuda", "--save_bet_mask", "--disable_tta",
    ]


def test_batch_output_mapping_returns_to_source_hierarchy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = make_config(tmp_path)
    relative = Path("source_folder/OAS30001_MR_d0000.nii.gz")
    source = config.raw_mri_dir / relative
    source.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((5, 5, 5), dtype=np.float32), np.eye(4)), source)

    def fake_batch(input_dir: Path, output_dir: Path, **_kwargs):
        for staged in input_dir.glob("*.nii.gz"):
            shutil.copy2(staged, output_dir / staged.name)
            shutil.copy2(staged, output_dir / f"{staged.name[:-7]}_bet.nii.gz")

    monkeypatch.setattr(pipeline, "run_hdbet_batch", fake_batch)
    mapping = prepare_hdbet_batch([relative], config, batch_index=1, force=False)
    assert Path(mapping[relative]["staged_input"]).name != relative.name
    assert (config.intermediate_dir / "skullstripped" / relative).is_file()
    assert (config.intermediate_dir / "skullstripped" / relative.with_name("OAS30001_MR_d0000_bet.nii.gz")).is_file()


def _successful_postprocess(path: Path, _config: PreprocessingConfig, *, hdbet_status: str) -> dict:
    return {
        "relative_path": path.as_posix(), "status": "success", "hdbet_status": hdbet_status,
        "qc": {"qc_status": "PASS", "foreground_fraction": 0.1, "centroid_offset_voxels": 0.0, "qc_reasons": []},
    }


def test_dataset_reuses_existing_hdbet_outputs_without_batch_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = make_config(tmp_path)
    relative = Path("folder/one.nii.gz")
    write_manifest(config, [{"relative_path": relative.as_posix(), "eligible_for_training": True}])
    source = config.raw_mri_dir / relative
    source.parent.mkdir(parents=True)
    source.touch()
    write_valid_hdbet_pair(config, relative)
    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")
    monkeypatch.setattr(pipeline, "prepare_hdbet_batch", lambda *_args, **_kwargs: pytest.fail("batch should not run"))
    monkeypatch.setattr(pipeline, "_postprocess_hdbet_outputs", _successful_postprocess)
    report = process_dataset(config)
    assert report["summary"]["successfully_processed"] == 1
    assert report["scans"][0]["hdbet_status"] == "reused_existing"


def test_dataset_batches_missing_outputs_and_force_recomputes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = make_config(tmp_path)
    paths = [Path("folder/one.nii.gz"), Path("folder/two.nii.gz")]
    write_manifest(config, [{"relative_path": path.as_posix(), "eligible_for_training": True} for path in paths])
    for path in paths:
        source = config.raw_mri_dir / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
    calls: list[list[Path]] = []

    def fake_prepare(batch_paths, *_args, **_kwargs):
        calls.append(batch_paths)
        return {path: {"hdbet_status": "batched_recomputed", "batch_directory": "synthetic"} for path in batch_paths}

    monkeypatch.setattr(pipeline, "prepare_hdbet_batch", fake_prepare)
    monkeypatch.setattr(pipeline, "_postprocess_hdbet_outputs", _successful_postprocess)
    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")
    first = process_dataset(config)
    assert first["summary"]["successfully_processed"] == 2
    assert calls == [paths]
    calls.clear()
    for path in paths:
        output_paths = pipeline._scan_paths(path, config)
        output_paths["brain_file"].parent.mkdir(parents=True, exist_ok=True)
        output_paths["brain_file"].touch()
        output_paths["brain_mask_file"].touch()
    forced = process_dataset(config, force=True)
    assert forced["summary"]["successfully_processed"] == 2
    assert calls == [paths]


def test_metadata_path_is_outside_final_image_folder(tmp_path: Path):
    metadata = metadata_path_for(Path("folder/OAS30001_MR_d0000.nii.gz"), tmp_path / "processed")
    assert metadata == tmp_path / "processed" / ".metadata" / "folder" / "OAS30001_MR_d0000.json"


def test_existing_adjacent_metadata_is_migrated_to_metadata_hierarchy(tmp_path: Path):
    config = make_config(tmp_path)
    relative = Path("folder/OAS30001_MR_d0000.nii.gz")
    paths = pipeline._scan_paths(relative, config)
    paths["output_file"].parent.mkdir(parents=True)
    rng = np.random.default_rng(31)
    data = rng.normal(size=(128, 128, 128)).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.diag([1.5, 1.5, 1.5, 1])), paths["output_file"])
    legacy = paths["output_file"].with_name(f"{paths['output_file'].name}.metadata.json")
    legacy.write_text(json.dumps({
        "configuration_fingerprint": config.fingerprint(), "qc_status": "PASS", "qc_reasons": [],
        "mask_retention": {"removed_mask_voxel_count": 0},
    }), encoding="utf-8")
    assert pipeline._existing_output_status(paths["output_file"], paths["metadata_file"], config)
    assert paths["metadata_file"].is_file()
    assert not legacy.exists()


def test_corrupt_or_unacceptable_existing_final_is_not_reusable(tmp_path: Path):
    config = make_config(tmp_path)
    relative = Path("folder/OAS30001_MR_d0000.nii.gz")
    paths = pipeline._scan_paths(relative, config)
    paths["output_file"].parent.mkdir(parents=True)
    paths["output_file"].write_text("not a nifti", encoding="utf-8")
    paths["metadata_file"].parent.mkdir(parents=True)
    paths["metadata_file"].write_text(json.dumps({
        "configuration_fingerprint": config.fingerprint(), "qc_status": "FAIL",
        "mask_retention": {"removed_mask_voxel_count": 12},
    }), encoding="utf-8")
    with pytest.raises(RuntimeError):
        pipeline._existing_output_status(paths["output_file"], paths["metadata_file"], config)


def test_existing_resampled_mask_failure_becomes_qc_exclusion_without_output(tmp_path: Path):
    config = make_config(tmp_path)
    relative = Path("folder/OAS30001_MR_d0000.nii.gz")
    write_manifest(config, [{
        "relative_path": relative.as_posix(), "eligible_for_training": True,
        "target_class": 1, "target_label": "Early Impairment",
    }])
    source = config.raw_mri_dir / relative
    source.parent.mkdir(parents=True)
    source.touch()
    write_valid_hdbet_pair(config, relative)
    paths = pipeline._scan_paths(relative, config)
    paths["resampled_brain_mask_file"].parent.mkdir(parents=True)
    mask = np.zeros((140, 140, 170), dtype=np.uint8)
    mask[20:120, 20:120, 5:155] = 1
    nib.save(nib.Nifti1Image(mask, np.diag([1.5, 1.5, 1.5, 1])), paths["resampled_brain_mask_file"])

    report = process_dataset(config)

    assert report["summary"]["temporal_eligible"] == 1
    assert report["summary"]["model_ready"] == 0
    assert report["summary"]["preprocessing_excluded_qc"] == 1
    exclusion = report["exclusions"][0]
    assert exclusion["preprocessing_outcome"] == "EXCLUDED_QC"
    assert exclusion["target_class"] == 1
    assert exclusion["mask_retention"]["removed_mask_voxel_count"] > 0
    assert not paths["output_file"].exists()
    assert pd.read_csv(config.manifest_path).loc[0, "eligible_for_training"]


def test_batch_and_direct_hdbet_orchestration_preserve_preprocessing_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_dir = tmp_path / "raw"
    relative = Path("folder/scan.nii.gz")
    source = raw_dir / relative
    source.parent.mkdir(parents=True)
    rng = np.random.default_rng(23)
    nib.save(nib.Nifti1Image(rng.uniform(1, 2, size=(16, 16, 16)).astype(np.float32), np.eye(4)), source)
    direct = PreprocessingConfig(
        raw_mri_dir=raw_dir, manifest_path=tmp_path / "direct_manifest.csv",
        output_dir=tmp_path / "direct_output", intermediate_dir=tmp_path / "direct_intermediate",
        n4_maximum_iterations=(1,),
    )
    batched = PreprocessingConfig(
        raw_mri_dir=raw_dir, manifest_path=tmp_path / "batch_manifest.csv",
        output_dir=tmp_path / "batch_output", intermediate_dir=tmp_path / "batch_intermediate",
        n4_maximum_iterations=(1,),
    )
    write_manifest(batched, [{"relative_path": relative.as_posix(), "eligible_for_training": True}])

    def fake_single(canonical: Path, brain: Path, **_kwargs):
        brain.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(canonical, brain)
        mask = brain.with_name(f"{brain.name[:-7]}_bet.nii.gz")
        shutil.copy2(canonical, mask)
        return brain, mask

    def fake_batch(input_dir: Path, output_dir: Path, **_kwargs):
        for staged in input_dir.glob("*.nii.gz"):
            shutil.copy2(staged, output_dir / staged.name)
            shutil.copy2(staged, output_dir / f"{staged.name[:-7]}_bet.nii.gz")

    monkeypatch.setattr(pipeline, "run_hdbet", fake_single)
    monkeypatch.setattr(pipeline, "run_hdbet_batch", fake_batch)
    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")
    assert process_scan(relative, direct)["status"] == "success"
    assert process_dataset(batched)["status"] in {"completed", "completed_with_warnings"}
    direct_data = nib.load(str(direct.output_dir / relative)).get_fdata(dtype=np.float32)
    batch_data = nib.load(str(batched.output_dir / relative)).get_fdata(dtype=np.float32)
    assert direct_data.shape == batch_data.shape == (128, 128, 128)
    assert np.allclose(direct_data, batch_data, rtol=0, atol=1e-6)
    assert metadata_path_for(relative, batched.output_dir).is_file()


def test_dataset_status_becomes_completed_with_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = make_config(tmp_path)
    write_manifest(config, [
        {"relative_path": "one.nii.gz", "eligible_for_training": True},
        {"relative_path": "two.nii.gz", "eligible_for_training": True},
    ])
    (config.raw_mri_dir / "one.nii.gz").touch()
    (config.raw_mri_dir / "two.nii.gz").touch()
    monkeypatch.setattr(pipeline, "require_hdbet", lambda: "hd-bet")
    monkeypatch.setattr(
        pipeline, "prepare_hdbet_batch",
        lambda paths, *_args, **_kwargs: {path: {"hdbet_status": "batched_recomputed", "batch_directory": "synthetic"} for path in paths},
    )
    monkeypatch.setattr(
        pipeline, "_postprocess_hdbet_outputs",
        lambda path, *_args, **_kwargs: _successful_postprocess(path, _args[0], hdbet_status="batched_recomputed")
        if path.name == "one.nii.gz"
        else {"relative_path": path.as_posix(), "status": "failed", "failure_reason": "synthetic_failure"},
    )
    report = process_dataset(config)
    assert report["status"] == "completed_with_failures"
    assert report["summary"]["preprocessing_failures"] == 1


def test_configuration_loads_successfully():
    config = load_config(PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    assert config.hdbet_device == "cuda"
    assert config.manifest_path.name == "mri_manifest.csv"
    assert config.output_shape == (128, 128, 128)
    assert config.crop_center_method == "hdbet_mask_bbox_center"
    assert config.hdbet_batch_size == 16
