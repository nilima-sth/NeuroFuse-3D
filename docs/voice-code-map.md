# Speech code map (`ml/voice/`)

The speech stream currently provides **descriptive measurements**. It is not a deployed Alzheimer's
speech classifier, and no diagnostic accuracy is claimed. The speech training dataset is not part of
this repository and is not present on every machine, so the training workflow below cannot be assumed
runnable. Voice screening is off by default (`VOICE_SCREENING_ENABLED=0`).

## Serves the Django application (runtime)

- `biomarkers.py`: descriptive speech measurements (no classifier, no thresholds).
- `cohort.py`: scores stored ADReSS test features for the demo cohort.
- `config.py`, `utils.py`: settings and helpers shared by the modules below.
- `pipeline.py`, `audio.py`, `features.py`, `lexicon.py` (+ `lexicon.json`), `transcription.py`, `ensemble.py`, `models.py`:
  the legacy voice-screening path, used only when voice screening is enabled.
- Registered artifacts: `artifacts/voice_ensemble/*` and `multimodal_finetuned.pt` (see `configs/model_manifest.json`).

## Research and training only (not imported by Django)

- `train_ensemble.py`, `train_fusion.py`, `finetune_model.py`, `dataset_loader.py`: model training.
- `adress_feasibility.py`: ADReSS feasibility measurements, run by `scripts/analyse_voice_training.py`.

## Planned follow-up

The research files can later move to `src/voice/`. That change touches packaging, `configs/ml_paths.py`,
the ruff exclusions in `pyproject.toml` and `scripts/analyse_voice_training.py`, so it should be done as its
own tested change. Nothing was moved in this refactor.

## Tests

`tests/voice/test_biomarker_feasibility.py` uses synthetic audio and transcripts only.
