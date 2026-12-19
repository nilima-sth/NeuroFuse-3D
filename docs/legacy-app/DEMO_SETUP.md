# NeuroFuse-3D reproducible demo

The demo uses two explicitly separate research datasets:

- OASIS-aligned MRI/clinical rows from `aligned_clinical_features.csv`.
- ADReSS voice recordings and transcripts from the separately downloaded `ADReSS-IS2020-data` directory.

These datasets do not contain the same subjects and must not be joined into a multimodal patient. OASIS records are marked `is_demo=True`, `source_dataset=OASIS`; voice examples remain ADReSS manifest entries.

## Prerequisites

From the repository root:

1. Install the project requirements.
2. Configure the Django settings/database as described in `README.md`.
3. Place the supplied `aligned_clinical_features.csv` beside the repository's `data/` directory.
4. Keep OASIS preprocessed fixtures under `data/data/preprocessed/<class>/`.
5. Optionally extract ADReSS under `ADReSS-IS2020-data/` for voice validation.

Run migrations, then run:

```powershell
cd django_app
python manage.py migrate
python manage.py setup_neurofuse_demo --doctor dr.chen
```

## Optional checked-in demo database

For an immediate populated start, `django_app/demo.sqlite3` is a sanitized demo snapshot containing only demo patients. It contains no developer-created patient and all account identities are anonymized. Copy it to `django_app/db.sqlite3` before starting the server, then sign in with:

```text
Username: demo.clinician
Password: <demo password, not stored in this repository>
```

The CSV/import workflow remains the canonical reproducible setup and is safe to rerun.

If the CSV is elsewhere:

```powershell
python manage.py setup_neurofuse_demo --doctor dr.chen --csv D:\datasets\aligned_clinical_features.csv
```

The command calls the idempotent OASIS importer. It creates or updates only records owned by the selected clinician with `is_demo=True` and `source_dataset=OASIS`; it never deletes user-created patients. It prints patient, snapshot, fixture-match, missing-fixture, and incomplete-row counts. To remove only the imported OASIS demo records, use the importer explicitly:

```powershell
python manage.py import_oasis_demo ..\aligned_clinical_features.csv --doctor dr.chen --purge
```

## Voice manifest

The manifest at `docs/voice-demo-manifest.json` maps ADReSS subjects to files, transcripts, and reference labels. It deliberately does not associate those subjects with OASIS patients.
