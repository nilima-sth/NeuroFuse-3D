"""Turn internal pipeline strings into copy a clinician can read.

These filters never change what is stored (ModelRun.output_payload, etc
keep the raw provider/vendor strings for provenance) -- they only affect
what gets rendered on a clinician-facing page.
"""

import re

from django import template

register = template.Library()


@register.filter
def probability_percent(value):
    """Display a stored probability or decision threshold as a percentage."""
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "—"

_TRANSCRIPT_SOURCE_LABELS = {
    "manual": "Entered by clinician",
    "unavailable": "Not available",
}

_WARNING_REWRITES = [
    (re.compile(r"^Xunfei transcription was unavailable.*$", re.IGNORECASE), "Automatic transcription was not available for this recording."),
    (re.compile(r".*SNR\s*[\d.]+\s*dB.*", re.IGNORECASE), "The recording was too noisy for a fully reliable result."),
    (re.compile(r"^No transcript was available.*$", re.IGNORECASE), "No transcript was available. Add one manually to continue."),
]

_GATE_PREFIX = re.compile(r"^Voice screening quality gate failed:\s*", re.IGNORECASE)


@register.filter
def humanize_transcript_source(value):
    if not value:
        return "Not available"
    if value in _TRANSCRIPT_SOURCE_LABELS:
        return _TRANSCRIPT_SOURCE_LABELS[value]
    if value.startswith("xunfei"):
        return "Automatic transcription"
    return "Automatic transcription"


@register.filter
def humanize_voice_warning(text):
    text = str(text or "")
    for pattern, replacement in _WARNING_REWRITES:
        if pattern.match(text) or pattern.search(text):
            return replacement
    return _GATE_PREFIX.sub("", text)
