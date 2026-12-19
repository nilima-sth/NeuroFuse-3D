# NeuroFuse-3D — User Guide

How to run the system and use every screen that exists today.

> **Status:** the app is working end to end and every page runs on the
> NeuroFuse skin. The dashboards from `NeuroFuse3D/` are ported; the old
> Tailwind skin has been removed. See
> [What is not wired up yet](#9-what-is-not-wired-up-yet) for the remaining gaps.
>
> **Research and educational use only.** No output here is a diagnosis.

---

## 1. Starting the system

### One-time setup

You have already done all of this; it is written down for a fresh machine.

```bash
cd <repository root>

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r django_app/requirements.txt
```

PostgreSQL 16 must be running and the `neurofuse` database must exist. Then
copy the environment template and fill in the real password:

```bash
cp django_app/.env.example django_app/.env
# edit django_app/.env and set DB_PASSWORD
```

`django_app/.env` is gitignored and must stay that way — it holds your database
password.

Create the schema and your first account:

```bash
cd django_app
../.venv/bin/python manage.py migrate
../.venv/bin/python manage.py createsuperuser
```

### Every time you want to use it

```bash
cd django_app
../.venv/bin/python manage.py runserver
```

Open **http://127.0.0.1:8000/**. Stop the server with `Ctrl+C`.

### Confirming it is healthy

```bash
../.venv/bin/python manage.py check                        # config errors
../.venv/bin/python manage.py makemigrations --check --dry-run   # "No changes detected"
../.venv/bin/python manage.py test core                    # 144 tests
```

---

## 1b. A five-minute first run

Start the server, then follow this in order. It exercises both roles end to end.

1. **Sign in as yourself** at `http://127.0.0.1:8000/login/` &mdash; email and
   password, not a username. Your account (`doctor@example.com`) is already a
   superuser and already has the doctor role.
2. **Look at your dashboard.** As a doctor you get caseload counters. They will
   read zero patients until step 3.
3. **Patients &rarr; Add patient.** Fill in a name and a date of birth. Save.
   The record is assigned to you automatically. Your dashboard and roster now
   show it.
4. **Open the record.** Screenings will be empty, and the page will say why:
   results belong to the person who runs them, so a record with no linked
   account has none.
5. **Create a patient account.** Sign out, go to `/signup/`, register with a
   different email. Public signup always creates a *patient*.
6. **Use it as that patient.** Log a wellness check-in, play a game, set a
   reminder, book an appointment. Watch the patient dashboard fill in.
7. **Run a voice screening** at `/test/`. Record 20&ndash;45 seconds. The result
   is saved and appears in the history below the form.
8. **Link the two.** Sign back in as yourself, open `/admin/` &rarr; Patients
   &rarr; your record, set **User** to the patient account, save.
9. **Look again.** The patient's screening now appears on their record, in
   `/reports/`, and in `/analytics/`.

Step 8 is the one people miss. Without it a patient record and a patient account
are unrelated rows.

## 2. Accounts and roles

There are **two roles**, stored on `UserProfile.role`:

| Role | How it is created | What it unlocks |
|---|---|---|
| **patient** | Anyone signing up at `/signup/` | Personal dashboard, wellness, games, reminders, screening |
| **doctor** | Only an admin, via `/admin/` | Everything above, **plus** the Patients section |

You sign in with **email address and password**, not a username.

### Promoting someone to doctor

1. Sign in at **http://127.0.0.1:8000/admin/**
2. **Users** → pick the person → scroll to the **User profile** panel
3. Set **Role** to `Doctor` → **Save**

The Patients link appears in their sidebar on next page load.

> A superuser created with `createsuperuser` gets a profile automatically via a
> signal, but its role defaults to **patient**. Promote yourself in `/admin/` the
> first time or the Patients section stays hidden.

### A security property worth knowing

The sign-in page shows a "Doctor / Admin" vs "Patient" tile picker. **That
picker grants nothing.** It only changes hint text. Your real access always
comes from `UserProfile.role` on the authenticated account, so choosing
"Doctor" on the way in does not give a patient the clinical pages.

The four seeded clinicians (Dr Sharma, Dr Patel, Dr Lopez, Dr Chen) exist so
appointment booking has someone to book with. They are created with an
**unusable password** and **cannot be signed into**. If you want one to be a
real login, set a password on it in `/admin/`.

---

## 3. Getting around

Once you sign in, the app looks the same for everyone &mdash; a purple bar across
the top, an icon rail down the left &mdash; but **what is in the navigation depends
on your role**. Both bars show the same links; the rail is just the icon version
for narrow screens.

### If you are a patient

| Nav item | URL | What it is |
|---|---|---|
| Dashboard | `/dashboard/` | Your latest screening, next appointments, wellness, MRI cases, last game |
| Reminders | `/reminders/` | Medication and task reminders, one-off or repeating |
| Appointments | `/appointments/` | Three-step booking, plus what you have coming up |
| Wellness | `/wellness/` | Daily check-in and your score trend |
| Games | `/games/` | Cognitive exercises and your scores |

### If you are a doctor

| Nav item | URL | What it is |
|---|---|---|
| Dashboard | `/dashboard/` | Your caseload: recently updated patients, latest results, who is booked with you |
| Patients | `/patients/` | Your roster, searchable and filterable by assessment |
| Screening | `/mri-analysis/` | Upload a scan, see your cases |
| Reports | `/reports/` | Every voice and MRI result across your patients, newest first |
| Analytics | `/analytics/` | Caseload split by assessment band and by modality |
| Schedule | `/schedule/` | Your own day, grouped by date |

### Reachable but not in the navigation

These work for anyone signed in, by typing the URL:

- `/test/` &mdash; **voice screening** plus your screening history
- `/xgboost-screening/` &mdash; voice screening with the full questionnaire wizard
- `/games/play/?game=matching` &mdash; a game directly (`matching`, `sequence`, `word_recall`)
- `/admin/` &mdash; Django admin, superusers only
- `/wellness/` and `/games/` are still reachable by a doctor. They show that
  doctor's own (usually empty) data, which is why they are not in the clinician
  navigation.

The clinician AI assistant and patient memory-chat widget have been removed
from the application. Their former pages and API endpoints are unavailable.

## 4. Running a voice screening

Go to **`/test/`** (quick) or **`/xgboost-screening/`** (with questionnaire).

**What you supply**

- **Voice sample** — a WAV recording. Record in the page or upload a file.
- **MMSE score** — required, 0–30.
- **Age** (60–90) and **sex** — optional at `/test/`, required on the
  questionnaire page.
- **Transcript** — optional, but see the box below.

> **Automatic transcription is currently switched off on this machine.**
> The pipeline is fully built (iFlytek IAT websocket, with an OST HTTP
> fallback), but `XF_APP_ID` / `XF_API_KEY` / `XF_API_SECRET` are not set, so
> it returns nothing and the screening silently proceeds on **acoustic
> features only** — you lose every language-based feature.
>
> Two ways to get language features today:
> 1. **Paste a transcript into the Transcript box.** Typed text is used as-is,
>    marked `source: manual`, and is the highest-priority input — it is checked
>    before transcription is even attempted.
> 2. **Set the three iFlytek credentials** in `django_app/.env` and restart.
>
> Either way the result page tells you which happened: look for the
> "Prediction is now based on the stable live feature set only" warning, which
> means no transcript was used.

**Recording that actually passes the quality gate**

| | Value |
|---|---|
| Absolute minimum length | **8 seconds** |
| Recommended length | **20–45 seconds** |
| Minimum transcript length | **8 words** |

Speak continuously — describe a picture, or recount your morning. Long silences
count against you because the gate measures *voiced* seconds, not wall clock.
A quiet room and a steady microphone distance matter more than expensive gear.

**What you get back**

One of three outcomes:

- **Alzheimer's Unlikely** — probability below the decision threshold
- **Alzheimer's Likely** — probability above it
- **Inconclusive** — *the model declined to decide.* This is not a third
  severity. It means the sample was too short, too quiet, too noisy, or too far
  outside the training distribution to answer honestly. **Re-record; do not
  read it as a negative result.**

Alongside the verdict you get quality signals — reliability, feature coverage,
outlier rate — plus plain-language warnings. A confident-looking percentage
with poor coverage deserves less trust than the number suggests.

**Where it goes.** If you are signed in, every run is saved and appears in your
history on `/test/`, in your dashboard's latest-result card, and on the
patient's detail page if their record is linked to your account. **Signed-out
runs are shown once and never stored.**

The **transcript text is deliberately never saved** — only its source, word
count, and confidence. It is recorded speech and nothing in the product needs
to keep it.

---

## 5. Running an MRI screening

Go to **`/mri-analysis/`**.

**What you supply**

- A **T1-weighted brain scan**, `.nii` or `.nii.gz`
- A **scan reference** (must be unique) and **scan date**
- Optional clinical fields that materially improve the result: MMSE, APOE
  genotype code, age at visit, education years, sex, parental dementia history,
  animal fluency, trail-making A/B, and other cognitive scores

**What happens next.** With no CUDA GPU, prediction runs **in a background
thread** — the page returns immediately and the case shows as *Processing*.
It updates itself when finished; you do not need to refresh manually. A 3D CNN
(ResNet34 or DenseNet121) produces class probabilities, and an XGBoost model
fuses those with the clinical fields.

**What you get back** — one of three levels:

| Result | Meaning |
|---|---|
| **Non-Demented** | No dementia features detected |
| **Early Impairment** | Early features present — specialist review suggested |
| **Moderate/Severe** | Substantial features present |

### Why three and not four

The source dataset labels four classes, but training merges **Very Mild
Dementia** and **Mild Dementia** into a single **Early Impairment** class
(`ml/mri/preprocessing/preprocess_v3.py:137-145`). That boundary is the hardest
one to separate reliably, and merging it improves real accuracy. So three is
what the deployed model can actually distinguish, and three is what the UI
shows.

Trained on **OASIS-3** T1w scans. The fusion stage used **803 sessions**
(642 train / 161 test); measured on that held-out test set
(`ml/mri/final_models/resnet34/fusion_report.json`):
**77.6% accuracy, 0.899 macro AUC.** Per class, Non-Demented is strongest
(F1 0.88) and Early Impairment is weakest (F1 0.61) — the merged middle band is
still the hard one. Read Early Impairment results with that in mind.

---

## 6. If you are a doctor: managing patients

**Patients → Add patient.** A record holds name, email, phone, date of birth,
stage, notes, and last visit. Age is computed from the date of birth.

**You only ever see your own patients.** Every query is scoped to you. Opening
another doctor's patient by guessing the URL returns **404**, not 403 — the
response deliberately does not confirm whether that record exists.

**Linking to a real account is optional.** A record with no linked account is
just your notes. Link it to a user account and their screening results start
appearing on their detail page — because screenings are run by, and owned by,
the signed-in person.

---

## 7. Day-to-day patient features

- **Wellness** — log sleep, **hydration in glasses**, mood, and walk minutes. Mood is five named states (calm / focused / tired / anxious / energetic), not a sad-to-happy scale. Latest entry and a score trend surface on your dashboard.
- **Games** — cognitive exercises. Each shows your best, average, plays, completions, and when you last played.
- **Reminders** — create them on the Reminders page. Each can repeat: one-off, daily, weekdays, or weekly.
- **Appointments** — pick a date and time window, then choose from the clinicians actually free in that slot.

All of this is **private to your account**. No wellness entry, game result, note, or reminder is visible to another user.

---

## 8. Where the data lives

PostgreSQL database `neurofuse`. To look directly:

```bash
cd django_app && ../.venv/bin/python manage.py dbshell
```

Or use `/admin/`, which is easier and safer.

Key tables: `core_userprofile` (roles), `core_patient` (clinical records),
`core_doctorprofile` (clinician directory), `core_voicescreening` (voice
results), `core_mricase` (MRI results), plus wellness, games, reminders,
appointments, and notes.

**Backups.** There is no automatic backup. Before anything risky:

```bash
pg_dump neurofuse > ~/neurofuse-backup-$(date +%F).sql
```

---

## 9. What is not wired up yet

Do not go hunting for these — they genuinely do not exist in the running app.

1. **No regional activation data.** The design's Memory / Attention /
   Visuospatial / Language bars have no source &mdash; the MRI model emits three
   class probabilities, not per-region maps. Those panels were dropped rather
   than filled with invented numbers; the MRI case page shows the real class
   probabilities instead.
2. **Automatic transcription is switched off** &mdash; see the box in &sect;4.
3. **The screening questionnaire is functional but lightly styled.** It runs on
   the new shell and its wizard works, but its inner markup still carries
   Tailwind utility classes that no longer resolve, so it looks plainer than
   the rest of the app.
4. **No email or notifications** &mdash; reminders surface in-app only.

Full detail in [`design-data-gap-audit.md`](design-data-gap-audit.md).

---

## 10. When something breaks

| Symptom | Cause and fix |
|---|---|
| `connection refused` on startup | PostgreSQL is not running: `sudo systemctl start postgresql` |
| `password authentication failed` | `DB_PASSWORD` in `django_app/.env` does not match the database role |
| `Invalid HTTP_HOST header` | Reaching the server by a hostname not in `ALLOWED_HOSTS`. Use `127.0.0.1:8000`, or set `DJANGO_ALLOWED_HOSTS` in `.env` |
| No Patients link in the sidebar | Your role is still `patient` — promote it in `/admin/` (see §2) |
| Every voice result is Inconclusive | Recording too short or too quiet. Aim for 20–45 seconds of continuous speech |
| Transcript always empty / no language features | iFlytek credentials not set — see the box in §4. Paste a transcript manually, or set `XF_APP_ID`, `XF_API_KEY`, `XF_API_SECRET` |
| MRI case stuck on Processing | Normal on CPU — it can take minutes. If it never finishes, check the `runserver` console for a traceback |
| Screening result vanished after viewing | You were signed out. Only signed-in runs are stored (§4) |
| `You have N unapplied migration(s)` | `../.venv/bin/python manage.py migrate` |

---

## 11. Before this ever leaves your machine

The current setup is **local development only**. Deploying as-is would be unsafe:

- **Set `DJANGO_SECRET_KEY`.** The fallback in `settings.py` is committed to git and must be treated as compromised.
- **Set `DJANGO_DEBUG=0`.** Debug mode shows tracebacks, source, and settings to anyone who triggers an error.
- **Set `DJANGO_ALLOWED_HOSTS`** to your real domain.
- **Serve over HTTPS.** Sign-in credentials and health data are sent in plain text otherwise.
- **Consider what patient data you are storing** and what rules apply to it where you are.

---

## 12. Related documents

- [`authentication-and-database.md`](authentication-and-database.md) — auth design, database setup
- [`data-ownership.md`](data-ownership.md) — how records are scoped to users
- [`design-data-gap-audit.md`](design-data-gap-audit.md) — design vs. data model, item by item
- [`testing.md`](testing.md) — the test suite and how to run it
