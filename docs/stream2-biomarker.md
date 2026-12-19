# Stream 2: descriptive speech measurements

## Delivered scope

The patient page has a **Speech measurements** action. An approved,
assigned clinician can upload a single-speaker WAV, save numerical measurements,
review history, and obtain a factual comparison with the previous saved assessment.

New assessments display the application's Cookie Jar picture and require the
clinician to confirm the uploaded recording describes it.

The clinician page now opens with a plain-language research summary and links to
the ADReSS challenge paper and a connected-speech review. Its result panel explains
the longest internal low-energy stretch as a measured quiet interval, including
possible non-clinical explanations. It does not call a quiet interval an Alzheimer's
marker, apply a diagnostic cutoff, or infer why the person was silent. The new
duration is available only on assessments measured after this addition; older saved
assessments show a note that this value was not recorded.

## Measured quantities

- Duration, sample rate, channel count and PCM bit depth.
- Fraction of samples close to digital clipping (absolute amplitude ≥0.999).
- Raw RMS and peak level in dBFS.
- Fraction of frame time below −40 dBFS and time above that threshold.
- Internal low-energy intervals lasting at least 250 ms, and their rate per minute.
- Duration of the longest qualifying internal low-energy interval.
- Approximate English word count and words per recording minute, when manually supplied.
