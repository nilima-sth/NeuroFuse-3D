"""Answer free-text questions by quoting the most relevant stored text.

The patient assistant searches that user's own records plus the general care
guide. The clinical assistant searches the doctor's own patient records. Both
return the best matching snippet with its source, or ``None`` when nothing is
close enough, so the caller can fall back to its normal reply.
"""

from django.utils import timezone

from ..knowledge_base import CARE_ARTICLES, CARE_GUIDE_SOURCE
from ..models import CareProfile, DoctorVisit, HealthNote, Patient
from . import llm, retrieval

CARE_GUIDE_NOTE = "This is general information, not a diagnosis."

PATIENT_SYSTEM = (
    "You are NeuroFuse's memory assistant, talking with a person who has memory "
    "concerns or their carer. Reply warmly in two or three short sentences. Use the "
    "reference material for any facts; if it does not cover the question, say so plainly "
    "and suggest asking a caregiver or doctor. Never give a diagnosis, medication doses, "
    "or emergency advice."
)
CLINICIAN_SYSTEM = (
    "You are NeuroFuse's clinical assistant for a doctor. Answer only from the reference "
    "material, which is drawn from this doctor's own patient records. Be concise and factual. "
    "If the material does not answer the question, say you could not find it. Never invent "
    "clinical values and never state a diagnosis."
)

CLINICIAN_WELCOME = (
    "I answer from your own patient records only. You can ask things like:\n"
    "- which patients are at the early impairment stage\n"
    "- what did the last MRI for a patient show\n"
    "- summarise a patient by name"
)

_GREETINGS = (
    "hi", "hello", "hey", "yo", "sup", "wassup", "whats up", "what's up",
    "good morning", "good afternoon", "good evening", "thanks", "thank you",
)

_STAGE_TERMS = {
    "non_demented": ("non demented", "non-demented", "not demented"),
    "early_impairment": ("early impairment", "early-impairment", "mild impairment", "early stage"),
    "dementia": ("dementia", "cdr 1", "mild dementia", "moderate", "severe", "advanced"),
    "pending": ("pending", "awaiting assessment", "unassessed", "not assessed"),
}


def answer_patient(user, question):
    matches = retrieval.search(question, _patient_documents(user), top_k=4)
    generated = llm.reply(PATIENT_SYSTEM, question, _context_block(matches))
    if generated:
        return generated
    if not matches:
        return None
    return _format(matches[0])


def answer_clinician(doctor, question):
    text = (question or "").strip().lower()
    if not text:
        return None
    if _is_greeting(text):
        return CLINICIAN_WELCOME
    roll_call = _stage_roll_call(doctor, text)
    if roll_call:
        return roll_call
    matches = retrieval.search(question, _clinician_documents(doctor), top_k=4)
    generated = llm.reply(CLINICIAN_SYSTEM, question, _context_block(matches))
    if generated:
        return generated
    if not matches:
        return None
    return "\n\n".join(_format(match) for match in matches[:2])


def _context_block(matches):
    return "\n\n".join(f"[{match.document.title} - {match.document.source}]\n{match.document.text}" for match in matches)


def _is_greeting(text):
    return len(text.split()) <= 3 and any(text == word or text.startswith(word + " ") for word in _GREETINGS)


def _stage_roll_call(doctor, text):
    if not any(word in text for word in ("which", "who", "list", "how many", "patients are", "patients at")):
        return None
    for stage, terms in _STAGE_TERMS.items():
        if any(term in text for term in terms):
            names = list(
                Patient.objects.filter(doctor=doctor, stage=stage)
                .order_by("full_name")
                .values_list("full_name", flat=True)
            )
            label = Patient.Stage(stage).label.lower()
            if not names:
                return f"No patients are currently recorded at the {label} stage."
            return f"{len(names)} patient(s) at the {label} stage: {', '.join(names)}."
    return None


def _format(match):
    document = match.document
    lines = [document.text.strip(), "", f"Source: {document.title} ({document.source})."]
    if document.source == CARE_GUIDE_SOURCE:
        lines.append(CARE_GUIDE_NOTE)
    return "\n".join(lines)


def _patient_documents(user):
    documents = [
        retrieval.Document(article["title"], article["text"], CARE_GUIDE_SOURCE)
        for article in CARE_ARTICLES
    ]

    for note in HealthNote.objects.filter(user=user)[:40]:
        label = f"Your {note.get_note_type_display().lower()} note"
        documents.append(retrieval.Document(note.title, note.details, f"{label}, {_date(note.created_at)}"))

    for visit in DoctorVisit.objects.filter(user=user)[:20]:
        text = " ".join(part for part in [visit.advice, visit.notes] if part).strip()
        if text:
            documents.append(
                retrieval.Document(f"Visit with {visit.doctor_name}", text, f"Doctor visit, {visit.visit_date}")
            )

    documents.extend(_care_profile_documents(user))
    return documents


def _care_profile_documents(user):
    try:
        profile = CareProfile.objects.get(user=user)
    except CareProfile.DoesNotExist:
        return []

    facts = [
        ("Doctor's advice", profile.doctor_advice),
        ("Home address", profile.home_address),
        ("Clinic address", profile.clinic_address),
        ("Hospital address", profile.hospital_address),
        ("Caregiver contact", _contact(profile.caregiver_name, profile.caregiver_contact)),
        ("Family contact", _contact(profile.family_contact_name, profile.family_contact)),
    ]
    if profile.next_checkup:
        facts.append(("Next check-up", f"Your next check-up is on {_date(profile.next_checkup)}."))

    return [
        retrieval.Document(title, value, "Your care profile")
        for title, value in facts
        if value and value.strip()
    ]


def _clinician_documents(doctor):
    documents = []
    for patient in Patient.objects.filter(doctor=doctor):
        documents.append(retrieval.Document(patient.full_name, _patient_summary(patient), "Patient record"))
        if patient.notes.strip():
            documents.append(
                retrieval.Document(f"{patient.full_name} - clinician notes", patient.notes, "Patient record")
            )
        scan = patient.mri_cases.exclude(findings_summary="").order_by("-scan_date").first()
        if scan:
            documents.append(
                retrieval.Document(
                    f"{patient.full_name} - MRI findings",
                    scan.findings_summary,
                    f"MRI scan {scan.scan_reference}, {scan.scan_date}",
                )
            )
    return documents


def _patient_summary(patient):
    parts = [f"{patient.full_name} is at the {patient.get_stage_display().lower()} stage."]
    if patient.age is not None:
        parts.append(f"Age {patient.age}.")
    parts.append(f"Sex: {patient.get_sex_display()}.")
    if patient.last_visit:
        parts.append(f"Last visit {patient.last_visit}.")
    return " ".join(parts)


def _contact(name, number):
    return " - ".join(part for part in [name, number] if part).strip(" -")


def _date(value):
    return timezone.localtime(value).strftime("%b %d, %Y")
