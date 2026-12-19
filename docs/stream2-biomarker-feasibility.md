# Stream 2: descriptive speech measurements and training feasibility

## Delivered scope

The research command processes the original ADReSS-IS2020 **training partition**,
one full recording and CHAT transcript per participant. It produces descriptive
measurements and a private integrity report. It does not fit a classifier or
derive clinical thresholds.

The Django patient page has a **Speech measurements** action. An approved,
assigned clinician can upload a single-speaker PCM WAV, save numerical measurements,
review history, and obtain a factual comparison with the previous saved assessment.
This module is independent of the retired voice classifier and works while
`VOICE_SCREENING_ENABLED=False`. No model artifact or ASR service is used.

New assessments display the application's Cookie Jar picture and require the
clinician to confirm the uploaded recording describes it. The server saves a
fixed picture reference (`cookie-jar-picture-v1`) with the measurements and
audit event; a posted free-text reference cannot override it. The saved picture
is shown beside new results and in their history. Existing assessments retain
their original task references and are not retroactively assigned this picture.

The clinician page now opens with a plain-language research summary and links to
the ADReSS challenge paper and a connected-speech review. Its result panel explains
the longest internal low-energy stretch as a measured quiet interval, including
possible non-clinical explanations. It does not call a quiet interval an Alzheimer's
marker, apply a diagnostic cutoff, or infer why the person was silent. The new
duration is available only on assessments measured after this addition; older saved
assessments show a note that this value was not recorded.

## Run the application

From the repository root:

```bash
.venv-django/bin/python django_app/manage.py migrate --settings=mindful_curator.settings.local
.venv-django/bin/python django_app/manage.py runserver 127.0.0.1:8000 --settings=mindful_curator.settings.local
```

Use a free port if 8000 is already occupied. Sign in as an approved clinician,
open **Patients → an assigned patient → Speech measurements**. The direct route
is `/patients/<patient_id>/voice-biomarkers/`.

For a demonstration, use a synthetic or consented personal recording; do not
create demonstration patients from ADReSS research participants. The new form
accepts mono PCM WAV, 8–48 kHz, 5–180 seconds, at most 20 MB. Patient recordings
require picture, single-speaker and consent confirmations. Optional manual English transcript text
provides an approximate word count and words per total recording minute. Nepali
recordings can receive technical energy measurements, but English tokenization
is not applied to a Nepali transcript and no Nepali diagnostic validity is claimed.

A synthetic eight-second tone/silence file is available at
`outputs/voice-biomarkers/demo/synthetic-tone-and-silence.wav`. It contains two
known internal low-energy intervals, for upload/measurement testing only. Label
it as synthetic and leave the transcript empty. It is not evidence of patient
speech or clinical validity. To generate another:

```bash
.venv/bin/python scripts/create_voice_measurement_demo.py \
  --output outputs/voice-biomarkers/demo/another-synthetic.wav
```

In the local development app, a clinician can upload this file only for a
patient marked as a demo record. Tick the **synthetic demo recording** option;
leave picture, patient-voice and consent confirmations unticked. The saved
assessment and audit event mark it as synthetic. It does not display the Cookie
Jar picture as its prompt or enter patient-visit comparisons. This option is
unavailable outside local debug mode or for non-demo patients.

Only numerical measurements, task reference, language, quality notices, method
version, clinician and creation time persist. Raw audio and transcript text are
not written to model fields, application media storage, or application logs by
this module. Django may spool a large upload into its temporary upload handler;
normal request cleanup removes that temporary file. Recording playback and ASR
are outside this module's scope. History dates are upload times, not independently
verified recording dates. The latest 20 assessments can be expanded on the page.

Migration `0020_voicebiomarkerassessment` adds a new table. Migration creation and
the full migration chain were tested against a fresh test database. After confirming
0019 was already applied locally, only the new 0020 migration was applied to the
existing development database; no existing clinical record was updated.

## Measured quantities

- Duration, sample rate, channel count and PCM bit depth.
- Fraction of samples close to digital clipping (absolute amplitude ≥0.999).
- Raw RMS and peak level in dBFS.
- Fraction of frame time below −40 dBFS and time above that threshold.
- Internal low-energy intervals lasting at least 250 ms, and their rate per minute.
- Duration of the longest qualifying internal low-energy interval.
- Approximate English word count and words per recording minute, when manually supplied.

Raw audio is neither normalized nor denoised. Frames are non-overlapping 25 ms
windows, with the final partial frame weighted by its actual sample count.
Leading/trailing low energy does not count as an internal interval. The −40 dBFS
and 250 ms settings define this measurement method; they are not dementia cutoffs.
Low-level recordings, ≥95% low-energy recordings, and >1% clipping generate
technical notices. These heuristics have not been clinically validated.

Do not describe energy as a validated voice-activity detector, linguistic pause
detector, speech impairment measure, or dementia probability. Noise, microphone
gain, placement and task duration affect these measurements.

## Deterministic comparison

The server compares with the immediately previous saved assessment of the same
patient. A comparison is suppressed when either sample has quality notices,
task/language/method differs, or the clinician has not confirmed consistent
prompt, microphone, placement and recording conditions.

Otherwise it reports the numeric change in low-energy proportion in percentage
points, and the before/after word-rate estimates if both transcripts were supplied.
It applies no arbitrary 5% deterioration threshold. It does not infer decline,
severity, or clinical significance. First assessments receive baseline wording.
The same patient may vary between tasks, languages and recording environments;
the ADReSS cross-sectional dataset cannot validate longitudinal deterioration rules.

## Research command

Use the existing `.venv` (NumPy only; no new dependency installation):

```bash
.venv/bin/python scripts/analyse_voice_training.py \
  --train-root /path/to/ADReSS-IS2020-data/train \
  --output outputs/voice-biomarkers/new-training-run
```

The output directory must be new, outside the dataset. Within the repository it
must be under ignored `outputs/`. It is created mode 0700 and files mode 0600.

- `participant_manifest.csv`: **private**, one row per participant; relative audio
  and transcript paths, SHA-256 hashes, labels, status, measurements and exclusions.
  No raw transcript, MMSE, age or sex values are copied into this manifest.
- `aggregate_report.json`: cohort counts, integrity, distributions, quality flags,
  method parameters, Python/NumPy versions, source/metadata hashes and manifest hash.
- `FEASIBILITY_REPORT.md`: readable aggregate comparison and methodological limits.

The command accepts the extracted `train` directory with the expected layout and
54 metadata participants per class. It refuses test paths, escaping symlinks and
overwriting earlier outputs. It checks missing/orphan modalities, participant ID
duplicates across/within classes, exact duplicate audio/transcript hashes,
unreadable audio/text and usable timestamp windows. Participant failures are
recorded using fixed reason codes. Incomplete/duplicate cohorts return exit code 2.
The guard checks directory structure/counts, not independent proof of archive provenance.

The command reads neither normalized chunks nor the official test partition.
It creates no classifier, no probability, no training/validation split, and no
accuracy estimate. Any later classifier must keep all material for a participant
in one fold, tune within training data, and reserve the official test for the
locked final evaluation. Dataset licensing must be confirmed separately.

## Participant-only CHAT analysis

Main `*PAR:` tiers and their continuation lines are parsed. Headers, `*INV:` and
dependent tiers do not enter lexical counts. Common annotations, timestamp
bullets, unintelligibles, fragments and omitted words are excluded approximately.
Spoken repetitions remain; repetition/retracing markers and the English filler
set `uh`, `um`, `erm`, `hmm` are counted separately. This is a documented subset
parser, not a replacement for CLAN; lexical diversity depends on sample length.

Audio analysis selects single-bullet participant intervals with valid timestamps
inside the recording, rejecting turns that overlap another timestamped speaker.
Unlocated interviewer speech remains a possible confound. Word-rate estimates
are withheld if participant timestamps overlap. Untimed/invalid/excluded turns
remain in overall transcript counts but not the timed word-rate numerator.
Distinct adjacent turns are never joined into artificial pauses. Corpus audio
measurements use selected participant windows, whereas the Django upload relies
on the clinician's single-speaker confirmation for the complete recording. Those
two scopes must not be treated as interchangeable diagnostic reference ranges.

## Observed training findings (2026-12-13)

The final report is local and ignored:
`outputs/voice-biomarkers/training-feasibility-20261213-verified/FEASIBILITY_REPORT.md`.

- 108/108 participants measured; 54 controls and 54 Alzheimer’s participants.
- No missing modalities, duplicate IDs, or exact duplicate full recordings/transcripts.
- 129 participant turns overlapping another speaker excluded (38 control, 91 AD).
- Seven participant turns with out-of-bounds timestamps excluded (5 control, 2 AD).
- Nine recordings had overlapping participant timestamps; timed word rate was withheld.
- Eleven recordings had very low participant-window RMS (<−50 dBFS).
- Median full recording length: 59.4 s control versus 78.4 s AD.
- Median interviewer turns: 3 control versus 6 AD.
- Approximate timed participant words/minute: 113.6 control (n=49) versus 97.9 AD (n=50).

These observations support technical feasibility and identify confounds. They
do not establish a significant group effect, measurement accuracy or diagnostic
utility. No test participant was evaluated and no model was trained. Reliable
pause/voicing claims require manual timing/speaker checks and an evaluated detector.

## Verification

```bash
.venv/bin/python -m pytest tests/voice -q
PYTHONPATH=src .venv/bin/python -m pytest tests/voice tests/mri -q
.venv-django/bin/python django_app/manage.py test core --settings=mindful_curator.settings.test --noinput
.venv-django/bin/python django_app/manage.py makemigrations --check --dry-run --settings=mindful_curator.settings.test
.venv-django/bin/python django_app/manage.py check --settings=mindful_curator.settings.test
```

Research tests cover known synthetic signals, PCM decoding/scaling/truncation,
participant filtering, CHAT continuations and markers, partial-frame accounting,
speaker overlap, cohort boundary checks, malformed/missing data and private outputs.
Django tests use synthetic audio and a fresh database; they cover approved/assigned
clinician access, patient/pending/other-clinician denial, CSRF, validation, persistence,
quality flags, comparisons, no retained source content and audit creation.
Browser appearance, microphone recording, real patient usage, clinical validity,
ASR, speaker diarization, classification and longitudinal thresholds remain unverified.

Verification results on 2026-12-13:

- New voice research tests: 24 passed, two subtests passed.
- Full Django core suite: 284 tests, OK, 20 skipped (existing retired assistant /
  unavailable restricted-cohort tests). The 14 new Django tests passed again
  after the final history/measurement changes.
- Combined voice/MRI research suite: 102 passed, three skipped, 13 subtests passed,
  four warnings. The three skips require unavailable XGBoost; warnings originate
  from existing Torch/MRI synthetic edge-case tests. An initial invocation lacked
  `PYTHONPATH=.../src` and failed collection; the documented command passed.
- Django system checks and migration drift check passed.
- Research manifest and source SHA-256 verification passed. All generated research
  outputs and CHAT transcripts are ignored by Git. No commit or push was made.
