# Data Dictionary

Status: implementation-aligned Phase 1 baseline.

| Record | Purpose | Primary owner/scope | Sensitive content | Retention/deletion state |
|---|---|---|---|---|
| `User` / `UserProfile` | Authentication and doctor/patient role | Account | Identity, email | Django admin only; no governed retention flow |
| `Patient` | Clinician roster record | Assigned `doctor`; optional linked `user` | Identity, contact, DOB, notes, stage | Protected doctor deletion; no consent/archive workflow |
| `Appointment` | Booking and clinician schedule | Requesting `user`, linked `patient`, assigned `doctor` | Contact and visit timing | Status updates exist; no reminders/audit trail |
| `MRICase` | MRI upload and decision-support result | Uploader plus linked patient/doctor policy | MRI, clinical inputs, result | Private download; no archival/deletion workflow |
| `InferenceJob` | Durable MRI processing state | One MRI case | Error state and case linkage | Deleted with case |
| `VoiceScreening` | Voice decision-support result | Account and optional patient | Scores/metadata; transcript text is not stored | No approved retention/deletion workflow |
| `WellnessEntry`, `Reminder`, `CognitiveGameResult`, `HealthNote`, `CareAlert`, `CareProfile`, `DoctorVisit`, `ChatMessage`, `MemoryTestResult` | Existing patient support records | Account `user` | Health and behavioral data | No governed retention/export workflow |
| `DoctorProfile` | Public/booking clinician directory | Optional linked account | Professional profile | Seed/admin managed |

## Integrity Rules

- Active appointments are unique by doctor, date, and time window for pending/confirmed states.
- Clinician-created voice/MRI assessments require an assigned patient in forms.
- MRI and voice uploads have explicit size and format checks before ML parsing.
- Result persistence errors propagate; a result is not presented as recorded when its database write fails.
- Database fields do not yet represent clinic tenancy, consent, encounter provenance, model version, reviewer/signature, amendments, or audit events. Those are blockers for clinical use.
