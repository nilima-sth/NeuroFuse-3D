import re

import numpy as np


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def normalize_text(text):
    text = text.replace("\r", " ").strip()
    return re.sub(r"\s+", " ", text)


def tokenize_text(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+", text.lower())


def split_sentences(text):
    parts = [s.strip() for s in re.split(r"[.!?;\n]+", text) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def coerce_optional_number(value):
    if value in (None, ""):
        return np.nan
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Could not parse numeric form value: {value}") from exc
