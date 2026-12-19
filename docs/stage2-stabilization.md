# Stage-two Django stabilization (2026-10-30)

## Baseline failures and disposition

The Stage 1 baseline was 235 Django tests with 32 errors and four failures.

| Baseline issue | Classification | Disposition |
|---|---|---|
| 31 errors referencing `clinical_assistant` or `memory_assistant` URL names | Outdated tests. `docs/legacy-app/user_guide.md` explicitly says these pages and APIs were removed, and `core.test_assistant_removed` already asserts their former routes return 404. | Kept the routes removed. Updated page lists to omit the retired page, converted relevant tests to assert 404 and no writes, and retained 18 old feature tests as explicit skips with reasons. Direct game, reminder, appointment, and patient access checks remain active. |
| Cohort demo error and failed response assertion | Restricted voice CSV data is intentionally absent from this repository. | Retained both data-dependent tests, with a skip only when the configured cohort CSVs are unavailable. The picker and invalid-case tests remain active. |
| Two doctor-directory failures | Genuine application bug: booking showed every clinician regardless of weekday, time window, or `accepting_patients`. | Filtered the directory using `DoctorProfile.is_available_on` for a requested slot. An additional test that expected unavailable doctors in the booking list was updated to assert the correct exclusion. |
| Patient navigation failure | Outdated test: patients now have their own reports page. | Asserted that patient reports are present and the clinician reports route is absent. No interface redesign was made. |

## Verification

- Django system check: passed.
- Full Django suite: **237 tests, passing; 20 skipped**. The skips are 18 retired assistant feature tests and two restricted cohort evaluation tests. Skipped tests remain in the tree with reasons; current route-removal and access tests run.
- Focused MRI upload and patient appointment/report tests: **15 passed**.
- MRI research suite: **99 passed, five subtests passed, four warnings**. Research code was not changed.
- Synthetic MRI upload tests use a temporary media directory. A valid NIfTI-1 header creates an MRI case, model-run record, and queued inference job without invoking prediction. Invalid NIfTI and invalid gzip files create neither a case nor a job. No real medical image or model inference was used.
- `git diff --check`: passed. A scan of 274 Git-visible files found no high-confidence credential patterns or sensitive filenames. Git ignore rules cover local `.env`, SQLite, uploads, virtual environments, and model binaries. No files are staged.

## Still unverified

The restricted 48-case voice cohort accuracy test needs the separately governed CSVs. Real MRI inference and worker completion, a full browser visual review, and workflows using clinical data were not exercised. The intentionally retired assistant pages remain unavailable. The old assistant service modules still exist as unused code; their removal can be considered separately after confirming no remaining callers.

Run locally using the commands in the root `README.md`. The Django application and MRI research environments remain separate.
