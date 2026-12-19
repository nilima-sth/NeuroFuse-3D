# Architecture Baseline

Status: Phase 1 development baseline, 2026-08-22. This describes implemented code, not a target compliance claim.

## Runtime Components

1. Django web process: authentication, clinician/patient pages, validation, authorization, and record writes.
2. Relational database: application records plus durable `InferenceJob` state. SQLite is local/test only; production settings require PostgreSQL.
3. Inference worker: claims database jobs and runs MRI preprocessing/inference outside the request lifecycle.
4. Private media directory: MRI files are served only through the authenticated `protected_media` view in local deployments. A production object-store design remains Phase 3.
5. Local model artifacts: native JSON voice models, MRI PyTorch weights, and joblib MRI fusion models. Every load is checked against `configs/model_manifest.json`.
6. Optional transcription provider: voice audio may leave the system when external transcription credentials are configured. Do not enable this for health data without an approved vendor, contract, region, consent, and retention policy.

## Request And Data Flow

MRI: authenticated user -> validated NIfTI upload -> `MRICase` with owner/patient -> queued `InferenceJob` -> worker -> preprocessing -> verified model artifacts -> result persisted -> authorized detail/status view.

Voice: authenticated user -> bounded upload -> quality gate/transcription/features -> verified ensemble -> `VoiceScreening` persisted -> result rendered. Clinicians must select one of their assigned patients; patient users can only create their own result.

Appointments: patient request -> assigned clinician and explicit patient link when available -> database-enforced active-slot uniqueness -> clinician-owned schedule/status update.

## Trust Boundaries

- Browser to Django: untrusted input; CSRF, authentication, form validation, output escaping, and object-level filtering apply.
- Django to media: sensitive clinical files; no static media route exists.
- Worker to model files: serialized code/data boundary; manifest verification and restricted PyTorch loading apply.
- Application to transcription vendor: external disclosure boundary; currently optional and not approved for clinical deployment.
- Doctor role: role and approval are server-side profile attributes. Clinic/tenant membership does not exist yet, so real multi-clinic use is prohibited.

## Current Ownership Rules

- Patient-owned wellness, reminders, games, notes, chats, and voice results filter by `user`.
- Clinicians reach `Patient` rows only through `doctor=request.user`.
- MRI access is granted to uploader, assigned patient clinician, or linked patient account.
- Appointment visibility is granted to the requesting user, linked patient account, or assigned doctor.

## Deferred Boundaries

Clinic organizations, staff memberships, consent, encounters/orders, report approval, amendment history, audit events, object storage, queues with process termination, and EHR/PACS integration are Phase 2/3 work. Until those exist, use synthetic or de-identified data only.
