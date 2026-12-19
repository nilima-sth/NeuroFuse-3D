# Design → Django data gap audit

Every screen in `NeuroFuse3D/dashboard.html` (doctor) and
`dashboard-lite.html` (patient), checked field by field against what the Django
app can actually supply today.

The question this answers: **which panes would render blank or wrong if wired up
as-is?** Anything marked *No source* has no model, no view context, and no ML
output behind it — it would render empty.

Audited against the design files as of the nav/binding fixes, and
`core/models.py`, `core/views.py`, `ml/mri/`, `ml/voice/` as they stand.

---

> **Status note.** Blockers §1.1 and §1.2 have since been **fixed** — see
> `docs/data-ownership.md`. They are left described here because the rest of the
> audit refers to them, and because §1.4–§1.5 are still open. Sections marked
> ✅ FIXED reflect the current code.

## 1. Blockers — these affect every screen

### 1.1 Most models have no owner — ✅ FIXED

Only **four** models have a user foreign key: `ChatMessage`, `Reminder`,
`MRICase`, `Patient`.

These have **none**:

| Model | Consequence |
|---|---|
| `Appointment` | Every user sees every appointment |
| `WellnessEntry` | Wellness charts pool all users' logs |
| `CognitiveGameResult` | Game scores are shared across accounts |
| `MemoryTestResult` | Same |
| `DoctorVisit`, `HealthNote`, `CareAlert` | Same |
| `CareProfile` | Worse — see below |

Both dashboards are per-person by design ("Your reminders", "78% Wellness
Score"). Until these carry an owner, every per-user number on both dashboards is
really an all-users number. This is also a privacy problem independent of the
re-skin.

`CareProfile` is a hard singleton — `get_care_profile()` in `core/chatbot.py`
does `CareProfile.objects.get_or_create(pk=1)`. **One care profile for the
entire application.** The doctor dashboard's right sidebar (patient name, age,
care-plan status, event counts) reads from exactly this.

### 1.2 There are two unrelated notions of "doctor" — ✅ FIXED

| | What it is | Where |
|---|---|---|
| `AVAILABLE_DOCTORS` | Hardcoded Python list of 4 dicts — name, specialty, weekdays, windows | `core/views.py:164` |
| `Patient.doctor` | Real `User` FK | `core/models.py` |
| `Appointment.doctor_name` | Free-text string copied from the list above | `core/models.py` |

A clinician who signs in **cannot see the appointments booked with them**, because
`Appointment` stores the string `"Dr Sharma"`, not a foreign key to their
account. The doctor dashboard's "Today's Schedule" and "Pending Requests" both
depend on that link existing.

`Appointment` also has no patient FK, so "my appointments" is not expressible
from either side.

### 1.3 Screening results are never saved  ✅ FIXED

`predict_voice()` is called in `xgboost_screening` and `voice_test`, rendered to
the page, and **discarded**. There is no model for a voice screening.

Everything below therefore has no source:

- Patient chart → "Screening history" table (design shows MRI / Voice / MMSE /
  MoCA / Lifestyle rows per patient)
- Doctor dashboard → "Last Screening Result" card
- Doctor dashboard → "Screening Risk Distribution — last 30 days, 12 screenings"
- The whole **Diagnostic Reports** page (12 rows in the prototype)

`MRICase` does persist MRI results, so MRI is the one modality with real history.

**Resolved.** `VoiceScreening` (migration `0009_voicescreening`) persists every
`predict_voice()` run for a signed-in user: outcome, probability, decision
threshold, the three quality signals (reliability, feature coverage, outlier
rate), the age/sex/MMSE actually supplied, transcript provenance and word
count, model source, warnings, provider scores, and diagnostics.

Deliberate choices:

- **The transcript text is not stored.** It is recorded speech content; only
  its source, word count, and confidence are kept. A test pins this.
- **Anonymous runs are not persisted.** Both screening views are reachable
  while signed out, so `record()` returns `None` rather than creating an
  ownerless row.
- **`record()` never raises.** A storage failure must not cost the user the
  result already on their screen; it logs and returns `None`.
- **An unrecognised label maps to `INCONCLUSIVE`**, never to `UNLIKELY` — a
  vocabulary change upstream must not read as a negative screen.

### 1.4 The MRI model is 3-class; the design shows 4

`ml/mri/models/cnn_architectures.py`:

```python
CLASSES = ["Non_Demented", "Early_Impairment", "Moderate_Severe"]
```

The design's filter pills and risk distribution use **Non Demented / Very Mild /
Mild Dementia / Moderate** — the original OASIS-3 CDR labelling. The deployed model
cannot output "Very Mild" or distinguish "Mild" from "Moderate".

`Patient.stage` has been aligned to the three real classes plus `pending`. The
design has **not** — decide whether to relabel the design or retrain to 4-class.

### 1.5 "Regional activation profile" has no backing data

The patient chart's headline feature — Memory / Attention / Visuospatial /
Language deviation bars, plus the AI interpretation and next-step text derived
from them — has **no source at all**.

`ml/mri/inference.py` returns:

```python
{"predicted_class": ..., "class_index": ..., "probabilities": {3 classes}, "backbone": ...}
```

Three class probabilities. Not four per-region scores. `MRICase.probabilities`
stores exactly that dict. Producing region-level output is model work, not
plumbing — it needs an attention/occlusion map over the 3D volume.

---

## 2. Patient dashboard (`dashboard-lite.html`)

### Games — the emptiest page

The design shows, per game: a **best score with a unit**, and a **Recent Game
Sessions** table (Game | Date | Score | Performance %).

`games` view supplies a static three-item list — `name`, `description`, `id` —
and nothing else. `games.html` renders only those three. **Every number on the
design's Games page has no source.**

| Design field | Status |
|---|---|
| Game names/descriptions | ✅ `games_list` matches all three |
| "Best score 8 / 10 words" | ❌ No per-game aggregate anywhere |
| "Best score Level 6" | ❌ No concept of level |
| "Best score 12 pairs · 48s" | ❌ No pairs count, **no duration field at all** |
| Recent sessions table | ❌ View passes no results |
| "Performance 80% / 60% / 92%" | ⚠️ `score` exists (0–100) but is not per-unit |

`CognitiveGameResult` stores `game_type`, `challenge`, `user_response`,
`is_successful`, `score`. One flat 0–100 score cannot express "8 / 10 words",
"Level 6", and "12 pairs · 48s" — those need a per-game unit, a max, and a
duration.

Note a naming trap that currently works but is fragile: the URL uses
`?game=sequence`, the model constant is `number_sequence`, and
`static/core/js/dashboard_games.js` translates between them (line 278 reads
`sequence`, line 212 posts `number_sequence`). Change one without the other and
saving silently 400s.

### Wellness — unit and vocabulary mismatch

| Design | Django | Verdict |
|---|---|---|
| Sleep (hrs) | `sleep_hours` | ✅ |
| Walk (min) | `walk_minutes` | ✅ |
| Wellness score /100 | `wellness_score` | ✅ |
| **Hydration (L)** — "1.8 L" | **`hydration_glasses`** (int 0–20) | ❌ **Unit mismatch** |
| Mood: 😔 😐 🙂 😄 😁 → "Okay / Good / Great" | `calm, focused, tired, anxious, energetic` | ❌ **Semantic mismatch** |
| "This Week" 7-day bar chart | View passes `history[:5]` | ❌ Wrong window, no series |
| "7-day avg: 74.3" | `average_score` over 5 rows | ⚠️ Close, wrong period |
| "↑ 4% this week", "↑ Good trend" | — | ❌ No prior-period comparison |

The mood mismatch is the awkward one: the design's five faces are a **satisfaction
scale**, Django's five moods are **unordered categories**. "🙂 Good" does not map
onto "focused". One of the two has to change — a scale cannot be derived from
categories.

### Reminders

| Design | Django | Verdict |
|---|---|---|
| Filter pills: Medicine/Meal/Sleep/Routine/Exercise | `ReminderType` has all five + `appointment` | ✅ |
| Title, time | `title`, `reminder_at` | ✅ |
| Completed state | `is_completed` | ✅ |
| Per-user | `Reminder.user` | ✅ |
| **"Daily at 8:00 PM"** | Single `DateTimeField`, no repeat field | ❌ **No recurrence** |
| Badges: Overdue / Due soon / Upcoming / In 4 days | Derivable from `reminder_at`, but view computes none | ⚠️ Needs view work |

Reminders is the **best-matched page in either dashboard** — recurrence is the
only real gap.

### Appointments

| Design | Django | Verdict |
|---|---|---|
| Status pills: All/Pending/Confirmed/Completed | `Status` matches (+`cancelled`) | ✅ |
| Doctor name, date, time, notes | Present | ✅ |
| **"Neurologist"** | `AVAILABLE_DOCTORS[].specialty` exists but is **not stored on the appointment** | ⚠️ Lost at save |
| **"Bir Hospital"** | No field anywhere | ❌ |
| Confirm / Reschedule / Cancel actions | Only status field; no reschedule flow | ❌ |
| "My appointments" | No user FK — see §1.1/1.2 | ❌ |

### Patient dashboard tiles

| Design | Status |
|---|---|
| "3 Reminders Due Today" | ❌ Not computed (data exists) |
| "2 Appointments This week" | ❌ View counts *all future*, not this week |
| "78% Wellness Score ↑ 4%" | ⚠️ Latest score yes; delta no |
| 7-day wellness chart | ❌ See Wellness |
| Upcoming appointments / Active reminders lists | ✅ Data exists |

The current `dashboard` view also passes `total_patients` and `mri_cases` —
clinician metrics that the patient design does not show.

### Memory Assistant

The best-supported feature in the app. `ChatMessage` is user-scoped, the
chatbot has quick actions, and it already creates reminders, appointments,
doctor visits, health notes, and alerts. The design's chat pane is a **subset**
of what exists. ✅

---

## 3. Doctor dashboard (`dashboard.html`)

| Pane | Design shows | Status |
|---|---|---|
| Patient Roster | name, initials, age, gender, city, status, last scan | ⚠️ `Patient` has name/DOB→age/stage. **No gender, no city, no initials** |
| Patient chart header | as above | ⚠️ Same |
| Regional activation | 4 region bars | ❌ §1.5 |
| AI interpretation / next step | derived from band | ❌ Depends on regions |
| Screening history | multi-modality per patient | ✅ voice persisted (§1.3); MRI via MRICase |
| Medical history | list | ❌ `Patient.notes` is one free-text blob, not a list |
| Current medications | list | ❌ No medication model |
| Care plan | list | ❌ No care-plan model |
| Export Report | print view | ✅ Client-side; works once data exists |
| Diagnostic Reports page | 12 screenings | ❌ §1.3 |
| Analytics page | cohort by assessment, by modality | ⚠️ Cohort derivable from `Patient.stage`; modality counts need §1.3 |
| Pending Requests (approve/reschedule/decline) | patient, age, datetime, reason | ⚠️ `Appointment.status` supports it; **no doctor link** (§1.2), no age |
| Today's Schedule | time, patient, **visit type**, status | ❌ No `visit_type` field |
| Appt detail modal | phone, email, history, notes | ⚠️ `email` ✅; **no phone on `Appointment`**; history ❌ |
| Week calendar | booked/free blocks | ✅ Derivable from `Appointment` |
| Booking modal | specialty, doctor, date, slot, reason, contact | ⚠️ 3-step flow exists; specialty not persisted |
| Right sidebar: name, **age, gender** | `CareProfile` has neither | ❌ + singleton (§1.1) |
| Right sidebar: memory/confusion event counts | `CareProfile.repeated_forgetfulness_count`, `confusion_count`, `repeated_question_count` | ✅ Fields exist |
| Right sidebar: Care Alerts | `CareAlert` (type/message/created_at) | ✅ Matches well |
| Right sidebar: Recent Activity feed | mixed-model timeline | ❌ No aggregation; needs a union across 4+ models |
| Screening Risk Distribution | 4 bands, 30 days | ❌ §1.3 + §1.4 |
| Multimodal Upload: clinical metadata (age, MMSE, APOE) | `MRICase.clinical_data` JSON + `MRICaseForm` has all three | ✅ |

---

## 4. What to fix, in order

Ordered by how much else depends on it.

1. ~~**Add owners.**~~ ✅ **Done** — migrations 0005/0006. See
   `docs/data-ownership.md`.
2. ~~**Unify the doctor identity.**~~ ✅ **Done** — migrations 0007/0008. See
   `docs/data-ownership.md`.
3. **Add a screening-result model.** Persist `predict_voice()` output alongside
   `MRICase`. Unlocks screening history, the Reports page, the risk
   distribution, and the "last result" card in one go.
4. **Settle the class vocabulary** (§1.4) — relabel the design to three, or
   retrain to four. Everything downstream displays it.
5. **Fill the small field gaps**: `Patient.gender`/`city`; `Appointment.specialty`,
   `location`, `phone`, `visit_type`; `Reminder` recurrence; wellness hydration
   unit and the mood scale.
6. **Add the game aggregates**: per-game unit + max + duration on
   `CognitiveGameResult`, and pass best-scores plus recent sessions into the
   `games` view.
7. **Decide on regional activation** (§1.5). It is the patient chart's centrepiece
   and it is model work, not plumbing. If it is not happening, the chart needs a
   redesign around class probabilities.

Items 1–3 are structural and should land before porting any doctor pane. Items
5–6 can be done per-page during the port.
