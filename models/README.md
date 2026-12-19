# Model artifacts

`models/artifacts/` holds locally stored model bundles. Its contents are ignored by Git
(only `.gitkeep` is tracked) because checkpoints are large and the bundle includes a private
participant-exclusion list.

## Frozen binary Fusion Model

Expected location: `models/artifacts/binary_v1/`

Required files: `model.json`, `thresholds.json`, `preprocessor.json`, `fusion.ubj`,
`cnn_0.pt`, `cnn_1.pt`, `cnn_2.pt`. (`clinical_only.ubj`, `model.sha256` and
`excluded_final_subjects.json` are kept with the bundle for provenance but are not loaded by the app.)

There are two separate integrity checks:

- **At load time:** `ml/mri/binary_fusion.py` checks the bundle every time it loads it. It compares
  `model.json` with a SHA-256 pinned in the code, then compares each checkpoint and model file with the
  hashes listed in `model.json`. If anything differs, the application refuses to load the model.
- **On demand:** `configs/model_manifest.json` registers the same files, and
  `python django_app/manage.py verify_model_artifacts` checks them against that manifest. This is a
  management command you run yourself (for example after copying the bundle); it does not run when the
  bundle is loaded.

Never edit these files. The two checks are independent, so keep both.

To use a different location, set `MRI_BINARY_ARTIFACT_DIR` in `django_app/.env`.
Training and evaluation outputs are never written here; `scripts/run_mri_binary.py` requires an
external workspace outside the repository.
