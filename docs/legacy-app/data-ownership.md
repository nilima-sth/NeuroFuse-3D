# Data ownership and the doctor directory

Two structural changes that had to land before any dashboard screen could be
ported. Both were identified in
[design-data-gap-audit.md](design-data-gap-audit.md) §1.1 and §1.2.

Both were applied while every affected table was **empty**, so there was no
backfill and no data migration risk. Doing either later would have meant
rewriting live rows.

---

## 1. Every care record now has an owner

### The problem

Only `ChatMessage`, `Reminder`, `MRICase`, and `Patient` had a user foreign key.
These did not:

`WellnessEntry`, `CognitiveGameResult`, `MemoryTestResult`, `DoctorVisit`,
`HealthNote`, `CareAlert`, `CareProfile`.

Every one of them was queried unfiltered, so **each user saw every other user's
data**: wellness history, game scores, memory-test results, care alerts.
`CareProfile` was worse than global-by-accident — it was global *by design*:

```python
def get_care_profile() -> CareProfile:
    profile, _ = CareProfile.objects.get_or_create(pk=1)   # one row. for everyone.
    return profile
```

### The change

Migrations `0005_add_owner_fks` and `0006_owner_fks_required`.

| Model | Field |
|---|---|
| `WellnessEntry` | `user` FK, `related_name="wellness_entries"` |
| `DoctorVisit` | `user` FK, `related_name="doctor_visits"` |
| `MemoryTestResult` | `user` FK, `related_name="memory_results"` |
| `CognitiveGameResult` | `user` FK, `related_name="game_results"` |
| `HealthNote` | `user` FK, `related_name="health_notes"` |
| `CareAlert` | `user` FK, `related_name="care_alerts"` |
| `CareProfile` | `user` **OneToOne**, `related_name="care_profile"` |

All are `CASCADE` and **non-nullable** — a care record without an owner is not a
meaningful thing to store.

`get_care_profile()` now takes the user and returns their own row.
`create_alert()`, `summarize_memory_score()`, `get_due_reminder_text()`,
`try_create_reminder_from_text()`, and the three game/word-recall prompt starters
all take a user too, and every read in `build_private_assistant_state()`,
`dashboard()`, and `wellness()` filters by it.

### A second bug this exposed

`Reminder.user` was nullable, and the chatbot's two `Reminder.objects.create()`
calls never set it. Reminders created by conversation were therefore owned by
nobody — invisible to the person who asked for them, while
`get_due_reminder_text()` read *everyone's*. Both are fixed; the field is still
nullable for legacy rows.

### Rules going forward

- **Never query these models unfiltered in a view.** Start from
  `Model.objects.filter(user=request.user)`.
- **Never call `form.save()` directly** for them — use `commit=False`, set
  `user`, then save.
- When adding a per-user model, add the FK in the same migration as the model.
  Retrofitting is only free while the table is empty.

Covered by `PerUserIsolationTests` (7 tests), each asserting the negative: that
user B *cannot* see user A's row.

---

## 2. One doctor identity instead of three

### The problem

There were three unrelated notions of "doctor":

| | What it was |
|---|---|
| `AVAILABLE_DOCTORS` | A hardcoded list of four dicts in `core/views.py` |
| `Appointment.doctor_name` | Free text, copied from that list at booking |
| `Patient.doctor` | A real `User` foreign key |

The consequence: **a clinician who signed in could not see the appointments
booked with them.** The appointment stored the string `"Dr Sharma"`, not a
reference to any account, and free text cannot be filtered on reliably. The
doctor dashboard's "Today's Schedule" and "Pending Requests" both depend on that
link.

`Appointment` also had no patient reference, so "my appointments" was not
expressible from either side.

### The change

Migrations `0007_doctor_directory` and `0008_seed_doctor_directory`.

**New model — `DoctorProfile`**, a OneToOne on `User`:

```
DoctorProfile
├── user                OneToOne -> User
├── display_name        shown to patients when booking
├── specialty / hospital / phone / photo
├── weekdays            JSON, 0 = Monday
├── windows             JSON, values from Appointment.TimeWindow
└── accepting_patients  bool
```

`is_available_on(date, window)` replaces the weekday/window checks that were
inline in `get_available_doctors_for_slot()`, which now reads from the table.

**`Appointment` gained three relationships**, all nullable:

| Field | Meaning |
|---|---|
| `user` | The account that booked it. Null when a clinician books for someone with no account. |
| `patient` | The clinical `Patient` record, when one exists. |
| `doctor` | The clinician. **This is the one that makes `doctor.doctor_appointments` work.** |

`doctor_name` is kept as a display fallback for rows with no linked account. It
is no longer the thing you filter on.

### The seeded accounts

Migration `0008` turns the four hardcoded doctors into real `User` rows with
`role=doctor` and a `DoctorProfile`. Names are unchanged (`Dr Sharma`,
`Dr Patel`, `Dr Lopez`, `Dr Chen`).

**They are created with an unusable password.** Nobody can sign in as them until
an administrator sets one in `/admin/`. A seeded account with a known password
would be a back door into clinician-only pages, and
`test_seeded_doctors_cannot_be_signed_into` pins that.

The migration is reversible — rolling back deletes the four users.

### Adding a clinician

1. Create the user in `/admin/` and set their profile role to **Doctor**
   (see [authentication-and-database.md](authentication-and-database.md)).
2. Add a **Doctor profile** row: display name, specialty, hospital, and the
   weekdays/windows they work.

They appear in the booking flow immediately. Clearing `accepting_patients`
removes them without deleting history.

Covered by `DoctorDirectoryTests` (8 tests).

---

## What this does *not* fix

Still open from the audit:

- **No screening-result model** (§1.3) — `predict_voice()` output is still
  discarded, so screening history, the Reports page, and the risk distribution
  have no source.
- **MRI is 3-class, the design shows 4** (§1.4).
- **No regional activation data** (§1.5).
- **Slot availability is still global.** `is_appointment_slot_available()` treats
  a time slot as booked if *any* appointment exists then, regardless of
  clinician. Now that doctors are real rows this should become per-doctor.
- **No doctor-facing schedule view yet.** The data layer supports
  `doctor.doctor_appointments`; nothing renders it. That lands with the doctor
  dashboard port.
