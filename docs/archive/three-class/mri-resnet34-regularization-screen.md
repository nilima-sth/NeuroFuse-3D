# ResNet34 from-scratch regularization screen

This experiment compares three MRI-only training configurations on the existing
scans. It does not change the frozen fusion system, load pretrained weights, or
evaluate the original test set. Its purpose is to test regularization before
spending time on another full nested fusion experiment.

| Trial | AdamW weight decay | Classifier dropout |
|---|---:|---:|
| baseline | 0.0001 | 0 |
| stronger_decay | 0.001 | 0 |
| stronger_decay_dropout | 0.001 | 0.2 |

The same 561 original training subjects are partitioned once into 448 fitting
and 113 development-validation subjects (stratified, partition seed 20261206).
The original 120 validation and 120 test subjects are excluded. This is a new
screening partition within already-used development data, not an untouched test.

Every new trial constructs a fresh MONAI 3D ResNet34 with `pretrained=False`.
No old model checkpoint initializes any trial. A canonical tensor digest is
recorded and compared to prove that each configuration begins with identical
random weights (initialization seed 42). The dropout layer has no parameters
and only wraps the existing final linear classifier.

All other settings remain matched: single-channel 128³ MRI; the existing
preprocessing and augmentation; AdamW learning rate 0.0001; physical batch size
1 with two-step accumulation; AMP; weighted cross entropy with sample-count
normalization; ReduceLROnPlateau on validation loss; and early stopping after
10 epochs without an increase in validation macro-F1, with a maximum of 60
epochs. Class weights are calculated only from the 448 fitting rows.

Training sample order and MONAI augmentation have independent, matched RNG
streams, so classifier dropout does not change which examples/augmentations
the other trials receive. A same-trial interrupted resume restores model,
optimizer, scheduler, AMP, Python/NumPy/Torch RNG, DataLoader generator and
nested MONAI augmentation RNG state. Cross-trial or incompatible resumes fail
configuration/hash checks.

Each trial selects its best checkpoint using validation macro-F1. The final
comparison also reports accuracy, Dementia recall, selected epoch and parameter
settings. A candidate is flagged for confirmation only if accuracy and macro-F1
both exceed the matched baseline without lower Dementia recall. No candidate is
automatically promoted or described as reaching 70% test accuracy. A promising
configuration needs confirmation across more development folds before updating
fusion and evaluating a separate untouched cohort.

All generated manifests, checkpoints, hashes and logs are outside the codebase:

`<external-workspace>/resnet34_regularization_screen_v1/`

Run from `<repository-root>`:

```bash
.venv/bin/python -B scripts/run_mri_regularization_screen.py run \
  --workspace <external-workspace>/resnet34_regularization_screen_v1 \
  --frozen-bundle <external-workspace>/fusion_blend_v2 \
  --background

.venv/bin/python -B scripts/run_mri_regularization_screen.py status \
  --workspace <external-workspace>/resnet34_regularization_screen_v1
```

CUDA access is required. The background process survives terminal closure but
must be resumed manually after a shutdown. Use the same `run --background`
command to resume: completed trial hashes are checked and those trials are
skipped. Active processes and file locks prevent duplicate launches. Source,
configuration, manifests and the existing frozen bundle are hashed before the
run and checked again before final comparison. At least 4 GiB free is required
before each trial. Completed results remain in this external workspace.

Code: `src/mri/training/regularization.py`,
`scripts/run_mri_regularization_screen.py`,
`configs/mri_resnet34_regularization_screen.yaml`.

Tests: `tests/mri/test_regularization_screen.py` checks original subject
exclusion, matched initial weights, disabled pretraining, the controlled
configuration differences, train-only class weights and exact next-augmentation
replay after restoring its RNG state. The real GPU run separately verifies
finite losses/gradients, optimizer step counts and checkpoint reloadability.
