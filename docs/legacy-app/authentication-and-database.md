# Authentication, Roles, and Database

How accounts, permissions, and data storage work in the NeuroFuse-3D Django app
(`django_app/`). Read this before touching anything under `core/` that deals with
users or access control.

---

## 1. Database: SQLite locally, PostgreSQL in production

The committed application supports two settings profiles. Local development
uses SQLite at `django_app/db.sqlite3` by default. Production uses PostgreSQL
and requires `NEUROFUSE_ENV=production`. The local SQLite file is not shared or
production data storage.

### Why not SQLite

Three reasons specific to this project, not general preference:

1. **Background writes.** MRI predictions run off the request cycle
   (`should_run_async` in `core/ml/mri_predictor.py`) and write results when they
   finish. SQLite serialises writers and raises `database is locked` under
   exactly this pattern.
2. **Concurrent sessions.** Doctors and patients use the app at the same time.
3. **Real constraints and types.** Roles, foreign keys, and the `JSONField`
   columns on `MRICase` (`probabilities`, `clinical_data`) are better served by a
   real server.

### Configuration

`mindful_curator/settings/local.py` selects SQLite unless
`DJANGO_USE_SQLITE=0`. `mindful_curator/settings/production.py` fails closed
and requires PostgreSQL connection variables:

```python
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.postgresql',
        'NAME': os.environ.get('DB_NAME', 'neurofuse'),
        'USER': os.environ.get('DB_USER', 'neurofuse_user'),
        'PASSWORD': os.environ.get('DB_PASSWORD', ''),
        'HOST': os.environ.get('DB_HOST', 'localhost'),
        'PORT': os.environ.get('DB_PORT', '5432'),
        'CONN_MAX_AGE': 600,
    }
}
```

Values are loaded from `django_app/.env` by `python-dotenv` at the top of
settings. **`.env` is gitignored and must never be committed.** A committed
`django_app/.env.example` documents the variable names with placeholder values —
copy it to `.env` and fill in real values.

`CONN_MAX_AGE = 600` keeps connections alive for ten minutes instead of
reconnecting on every request.

### First-time setup

Requires the `postgres` superuser:

```sql
CREATE DATABASE neurofuse;
CREATE USER neurofuse_user WITH PASSWORD '<choose-one>';
ALTER ROLE neurofuse_user SET client_encoding TO 'utf8';
ALTER ROLE neurofuse_user SET default_transaction_isolation TO 'read committed';
ALTER ROLE neurofuse_user SET timezone TO 'UTC';
GRANT ALL PRIVILEGES ON DATABASE neurofuse TO neurofuse_user;
\c neurofuse
GRANT ALL ON SCHEMA public TO neurofuse_user;
```

Two gotchas that cost time if missed:

- **`GRANT ALL ON SCHEMA public` is required on PostgreSQL 15+.** Non-owner roles
  can no longer create tables in `public` by default, and `migrate` fails with a
  permission error without it.
- **Running the test suite needs `CREATEDB`.** Django builds a throwaway
  `test_neurofuse` database per run:
  ```sql
  ALTER USER neurofuse_user CREATEDB;
  ```

Then, from `django_app/`:

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser   # use a real email - it becomes your login
```

The driver is **psycopg 3** (`psycopg[binary]`), not the older `psycopg2`.

### Verifying the active database

A misconfigured environment can leave the app on a different database than
expected. To confirm the active engine and schema:

```bash
python manage.py shell -c "from django.conf import settings; print(settings.DATABASES['default']['ENGINE'])"
python manage.py showmigrations
```

Migrations are committed to Git and keep the database schema consistent. Git
does not contain users, passwords, patient records, uploaded files, or other
database rows. Those require a managed database, backup/restore, fixtures for
non-sensitive demo data, and a separate account-provisioning process. Never
commit a real clinic database or a password in a migration.

---

## 2. User model and roles

### Structure

The app uses Django's **stock `User` model** plus a companion `UserProfile`
(`core/models.py`). A custom user model was deliberately avoided — swapping
`AUTH_USER_MODEL` after migrations exist is disruptive, and nothing here needs it.

```
User (django.contrib.auth)          UserProfile (core)
├── username  (set to the email)    ├── user      OneToOne -> User
├── email                           ├── role      "doctor" | "patient"
├── password  (hashed)              ├── full_name
├── first_name / last_name          ├── approved  (reserved, not enforced)
└── is_staff / is_superuser         └── created_at
```

`UserProfile.role` is the **single source of truth for authorisation**. Nothing
else — no form field, no session value, no request parameter — may determine a
user's role.

### The two roles

| Role | Created by | Purpose |
|---|---|---|
| `patient` | Public signup at `/signup/` | Care dashboard: reminders, wellness logs, cognitive games |
| `doctor` | An administrator in `/admin/` | Clinical dashboard: patient records, MRI analysis, screening results |

### Why there is no separate `admin` role

Django already ships one. `is_superuser`/`is_staff` plus the `/admin/` site cover
what an administrator actually does here — creating clinician accounts, fixing
data, inspecting records. Adding a third application role would mean maintaining
a third dashboard with no screens designed for it.

The sign-in page reflects this: its tile reads "Doctor / Admin" as a single
option. `is_doctor()` treats superusers as clinicians, so an admin sees
everything a doctor sees.

### Profiles are created automatically

`core/signals.py` hooks `post_save` on `User` and creates a missing profile. This
covers users made outside the signup form — `createsuperuser`, the admin site,
shell scripts, tests. Superusers and staff default to `doctor`; everyone else to
`patient`.

The signup form creates its profile explicitly, so the signal is a safety net,
not the primary path.

### Creating a doctor account

1. Sign in to `/admin/` as a superuser.
2. Create the user (or open an existing one).
3. In the **Profile** section inline on that user, set Role to `Doctor`.

There is no self-service route, by design — see below.

---

## 3. Security model

### Passwords are never stored

Django hashes with PBKDF2-SHA256 on save and compares hashes at login. Nobody —
including database administrators — can read a user's password. Django's password
validators (length, common-password, numeric-only checks) apply at signup.

### Email-based login

`core/auth_backends.py` defines `EmailBackend`, registered first in
`settings.AUTHENTICATION_BACKENDS`:

```python
AUTHENTICATION_BACKENDS = [
    'core.auth_backends.EmailBackend',
    'django.contrib.auth.backends.ModelBackend',
]
```

`EmailBackend` looks the user up by `email__iexact`, then verifies the password
hash. Keeping `ModelBackend` second preserves username login, so `/admin/`
superuser access keeps working.

Two deliberate details:

- **Duplicate emails fail closed.** Django's `User.email` column has no unique
  constraint. The signup form rejects duplicates, but if two ever exist, the
  backend refuses to guess and fails the login rather than signing someone into
  the wrong account.
- **Timing is equalised.** When no user matches, the backend still runs a
  password hash so response time does not reveal which addresses are registered.

### Roles cannot be self-assigned — the important part

The sign-in page shows "Doctor / Admin" and "Patient" tiles. **These are
presentation only.** They change the hint text and colours; they are not
submitted, and the server ignores any role value a client sends.

This matters because the original static design (`NeuroFuse3D/index.html`)
redirected straight to the dashboard on click:

```js
goDashboard: function () { window.location.href = 'dashboard.html'; }
```

In the mockup, anyone could reach the clinical dashboard by selecting a tile — no
credentials involved. The Django implementation removes that entirely.

Three layers enforce it:

1. **Signup cannot create doctors.** `PatientSignupForm` has no role field and
   hardcodes `role=patient`. Posting an extra `role=doctor` parameter changes
   nothing.
2. **Login reads the role from the database.** After authentication the server
   consults `request.user.profile.role`. A patient who selects the Doctor tile
   still lands on the patient dashboard.
3. **Every clinical view is guarded individually** with `@doctor_required`
   (`core/views.py`). This is the layer that actually protects data — without it
   a patient could reach a clinical page by typing its URL, bypassing the login
   page's redirect logic entirely.

```python
@login_required(login_url="login")
@doctor_required
def clinical_page(request):
    ...
```

`doctor_required` redirects anonymous users to login (with `?next=`) and raises
`PermissionDenied` (403) for authenticated non-doctors — it does not redirect
them, so the failure is explicit rather than a confusing bounce.

Use the helpers in `core/views.py` rather than reading `role` directly:

- `get_role(user)` — the stored role, or `None` when anonymous
- `is_doctor(user)` — true for doctors **and** superusers
- `role_home_url_name(user)` — post-login destination

### Guarding new pages — checklist

When adding a clinical page:

- [ ] Decorate the view with `@login_required` **and** `@doctor_required`
- [ ] Never trust a role from `request.POST`, `request.GET`, or the session
- [ ] Filter querysets by the requesting user where records are personal
      (`MRICase.objects.filter(user=request.user)`)
- [ ] Hiding a sidebar link is not access control — the URL is still reachable

### Secrets

`SECRET_KEY`, `DEBUG`, and `ALLOWED_HOSTS` read from the environment with
development defaults. **Before deploying anywhere non-local**, set
`DJANGO_SECRET_KEY` to a fresh random value, `DJANGO_DEBUG=0`, and
`DJANGO_ALLOWED_HOSTS` to your real hostnames. The committed default secret key
is marked `django-insecure-` and must not be used in production.

---

## 4. Patient records and per-doctor scoping

`Patient` (`core/models.py`) is the clinician-managed record the doctor
dashboard works from. It is **not** the same thing as a patient *account*:

```
Patient
├── doctor      FK -> User    the clinician it is assigned to (required)
├── user        OneToOne -> User, nullable   the linked account, if any
├── full_name / email / phone / date_of_birth
├── stage       pending | non_demented | early_impairment | moderate_severe
├── notes / last_visit
└── created_at / updated_at
```

`stage` mirrors `MRICase.AssessmentLevel` **exactly**, plus a `pending`
default for a patient who has not been assessed yet. That is deliberate: those
three are the only classes the deployed MRI model predicts
(`core/ml/mri_predictor.py::_CLASS_TO_CHOICE`), so a scan result can be copied
onto the patient record without a mapping table that would drift. Note that the
`NeuroFuse3D/` design mocks a **four**-class vocabulary (Non Demented / Very
Mild / Mild / Moderate) from the original OASIS-3 CDR labelling — the shipped model
cannot produce those. Do not add a stage the model cannot output.

Two creation paths are supported deliberately:

1. A doctor adds a record from `/patients/new/` for someone with no account —
   the common case, since the record usually exists before a login does.
2. If that person later signs up, the record is linked to their `User` via the
   nullable `user` field, so they can see their own data. Signup does **not**
   create or claim a record automatically; linking is a clinician action.

### Scoping is the security boundary

A clinician sees **only their own patients**. Every view goes through:

```python
def doctor_patients(user):
    return Patient.objects.filter(doctor=user)
```

and then `get_object_or_404(doctor_patients(request.user), pk=...)`. This
returns **404, not 403**, for another doctor's record — deliberately, so the
response does not confirm that the id exists.

Two rules when extending this:

- **Never accept `doctor` from posted data.** `PatientRecordForm` has no
  `doctor` field; the view sets `patient.doctor = request.user`. A posted
  `doctor=<other id>` is ignored, and `test_posted_doctor_field_is_ignored`
  pins that.
- **Never query `Patient.objects` directly in a view.** Start from
  `doctor_patients(request.user)`.

The "Patients" sidebar link is added in `build_layout_context` only for
clinicians. That is presentation — `@doctor_required` on each of the four views
is what actually enforces it.

---

## 5. Sign-in page

`/login/` and `/signup/` render **one template**, `templates/pages/login.html`,
with two tabs — matching the design, which puts both on a single screen. The
`active_tab` context value decides which pane opens.

The page deliberately does not extend `base.html`: the design is a full-bleed
split screen with no navbar or sidebar.

| File | Role |
|---|---|
| `templates/pages/login.html` | The page, both tabs |
| `static/core/js/auth_page.js` | Tab switching and tile toggling — cosmetic only |
| `core/views.py` | `login_view`, `signup_view` |
| `core/forms.py` | `EmailLoginForm`, `PatientSignupForm` |
| `core/auth_backends.py` | `EmailBackend` |
| `core/urls.py` | `login/`, `signup/`, `logout/` routes |

`templates/pages/signup.html` is left over from the previous implementation and
is **no longer rendered**.

### Porting notes

The design at `NeuroFuse3D/index.html` used its own `{{ expr }}` binding engine.
Those delimiters collide with Django template syntax, so every binding was
removed — not escaped — and replaced with real form rendering. If you re-port
from a newer design export, expect to do this again.

The design is also fixed-width by nature (`42%` left panel, `overflow:hidden`). A
`max-width: 900px` media query stacks the panels rather than letting content clip.

---

## 6. Known gaps

- **Approval flow is not enforced.** `UserProfile.approved` exists and defaults to
  `True`, but nothing checks it. The design's "requires care provider approval"
  copy describes intended future behaviour. To enable it: default to `False` for
  patient signups, check it in `login_view`, and add an approvals screen for
  doctors.
- **No password reset.** The "Forgot password?" link is inert. Wiring it needs
  Django's `PasswordResetView` and an email backend.
- **Email is not verified.** Signups are active immediately with no confirmation
  step.
