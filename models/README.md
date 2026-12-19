# Local model artifacts

The current application uses the **frozen binary Fusion Model**: three 3D ResNet34 checkpoints
whose MRI probabilities are averaged, followed by XGBoost with clinical measurements including MMSE.
Its version name is `fusion-binary-v1`.

## Expected bundle

Install the approved bundle locally at `models/artifacts/binary_v1/`, or supply its directory using
`MRI_BINARY_ARTIFACT_DIR` in the ignored `django_app/.env`. Artifact contents are excluded from Git.
Only the folder placeholder and these instructions belong in the repository.

| File | Purpose | Used by current application inference? |
| --- | --- | --- |
| `model.json` | Frozen identity, class order, thresholds, and artifact hashes | Yes |
| `preprocessor.json` | Saved clinical feature preprocessing | Yes |
| `thresholds.json` | Validation-selected decision thresholds | Yes |
| `fusion.ubj` | XGBoost MRI + clinical classifier | Yes |
| `cnn_0.pt`, `cnn_1.pt`, `cnn_2.pt` | Final 3D ResNet34 weights | Yes |
| `clinical_only.ubj` | Clinical-only evaluation control | No |
| `model.sha256` | Recorded metadata checksum | Not read by the current application loader |
| `excluded_final_subjects.json` | Private evaluation exclusion registry | Not read by the current application loader |

The bundle contains ten files. The application loader checks seven runtime files. Research
freezing/evaluation records cover the additional provenance files; keep the original bundle intact.
Each CNN checkpoint is approximately 254 MB. These are model artifacts, not Python source files.

## Integrity checks

Two checks have different entry points:

1. **Binary bundle loading:** `ml/mri/binary_fusion.py` compares `model.json` with a hash pinned in
   source, then verifies the files the application loads against the frozen metadata. It also
   checks class/feature/threshold compatibility. Successful bundle loading is cached in-process;
   these checks are not a continuous monitor of files changed afterward.
2. **Explicit manifest command:** `verify_model_artifacts` checks registered artifact hashes,
   sizes, and declared dependency versions. Run it after installing or copying artifacts:

```bash
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py verify_model_artifacts
```
