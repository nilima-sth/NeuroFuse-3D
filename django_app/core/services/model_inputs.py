"""Translate canonical clinical values into model-specific encodings."""

from core.models import Patient


def canonical_sex(value: str | None) -> str | None:
    """Return the stored human-readable value, or None for unknown input."""
    if value in {Patient.Sex.MALE, "0", "male", "M", "m"}:
        return Patient.Sex.MALE
    if value in {Patient.Sex.FEMALE, "1", "female", "F", "f"}:
        return Patient.Sex.FEMALE
    if value in {Patient.Sex.UNKNOWN, "", None, "2", "9", "unknown"}:
        return Patient.Sex.UNKNOWN
    raise ValueError(f"Unsupported clinical sex value: {value!r}")


def encode_sex_for_mri(value: str | None) -> float | None:
    """Encode canonical sex for the OASIS MRI fusion model (1/2)."""
    value = canonical_sex(value)
    return {Patient.Sex.MALE: 1.0, Patient.Sex.FEMALE: 2.0}.get(value)


def encode_sex_for_voice(value: str | None) -> float | None:
    """Encode canonical sex for the deployed voice model (0/1)."""
    value = canonical_sex(value)
    return {Patient.Sex.MALE: 0.0, Patient.Sex.FEMALE: 1.0}.get(value)
