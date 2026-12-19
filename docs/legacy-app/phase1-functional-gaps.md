# Phase 1 Form And Functionality Review

Status: verified against the 2026-08-22 Phase 1 implementation. This is not a claim of clinical completeness.

## Repaired In Phase 1

| Workflow | Prior defect | Implemented behavior |
|---|---|---|
| Password recovery | Login exposed a nonfunctional link | Complete Django reset request/email/token/password flow with generic responses |
| Logout | State change accepted by a link/GET | Authenticated CSRF-protected POST only |
| Login return URL | Unvalidated `next` destination | Same-host validation blocks open redirects |
| MRI assessment | Request-owned background thread and no durable retry | Database-backed job, worker command, retries, stale recovery, status polling |
| MRI/voice patient context | Clinician results could lack a patient record | Doctor forms require a patient from that doctor’s scoped roster |
| Clinical uploads | Extension-only MRI checks and unbounded voice reads | Size limits, nonempty checks, compressed NIfTI/header validation, protected download |
| Appointment dates/slots | Browser-only date limit and race-prone availability | Server-side dates, database uniqueness, conflict response, clinician status form |
| Patient timeline | Same-name fallback could attach unrelated appointments | Explicit patient foreign key only |
| MRI detail | Legacy row without a file crashed rendering | Download appears only when a file exists |
| Processing errors | Raw exceptions reached UI/records | Structured private logs and generic user reference/error state |

## Missing Forms That Block Clinic Use

These are intentionally deferred rather than implemented as unsafe shortcuts:

1. Clinic organization, location, and verified staff invitation forms with membership-scoped roles.
2. Patient invitation/account-link confirmation, duplicate identity reconciliation, and consent/withdrawal forms. Direct linking through admin has been removed from the UI.
3. Encounter and assessment-order forms that establish clinical indication, ordering clinician, modality, protocol, and provenance before inference.
4. Clinician review, approve/reject, amendment, electronic signature, and second-review forms for model outputs.
5. Structured cognitive history, medications, comorbidities, standardized screening instruments, caregiver permissions, care plans, referrals, and follow-up tasks.
6. Governed export, print, archival, correction, retention, legal hold, and deletion request forms.
7. MFA enrollment/recovery, SSO setup, emergency access, and administrator access-review forms.

## Known Functional Limits

- Doctor approval is a global flag; there is no clinic tenant boundary or staff role matrix.
- MRI jobs are durable, but native ML execution still needs process/container resource isolation.
- Password reset uses console email locally and requires SMTP in production.
- Appointment status changes are operational but are not yet audit-event records.
- Patient-facing wellness, memory assistant, and games remain secondary prototype features and should not displace the doctor review workflow.
- External transcription is provider-host allowlisted, but no clinical vendor approval, consent, residency, or retention evidence exists.
- There is no end-to-end result approval/reporting workflow, so all outputs remain research decision support.
