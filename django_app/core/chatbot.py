from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime, time, timedelta

from django.utils import timezone
from django.utils.dateparse import parse_datetime

from .models import (
    Appointment,
    CareAlert,
    CareProfile,
    ChatMessage,
    CognitiveGameResult,
    DoctorVisit,
    HealthNote,
    MemoryTestResult,
    Reminder,
)
from .services.assistant import answer_patient

PENDING_SESSION_KEY = "memory_assistant_pending_prompt"
DEFAULT_REMINDER_TIME = time(9, 0)
DEFAULT_APPOINTMENT_SLOTS = (
    time(9, 0),
    time(11, 0),
    time(14, 0),
    time(16, 0),
)

FORGETFUL_PHRASES = (
    "forget",
    "forgot",
    "do not remember",
    "don't remember",
    "cant remember",
    "can't remember",
    "not sure",
    "cannot recall",
)
CONFUSION_PHRASES = (
    "confused",
    "lost",
    "where am i",
    "what happened",
    "unclear",
)
LOW_MOOD_PHRASES = (
    "sad",
    "upset",
    "angry",
    "scared",
    "anxious",
    "lonely",
)
FAQ_RESPONSES = {
    "what is alzheimer": (
        "Alzheimer's disease is a brain disorder that slowly affects memory, thinking, and daily functioning. "
        "This assistant can support routines, but it does not diagnose the condition."
    ),
    "early symptoms": (
        "Common early symptoms include frequent forgetfulness, trouble following routines, repeating questions, "
        "confusion about time or place, and changes in mood or judgement."
    ),
    "warning signs": (
        "Warning signs include getting lost in familiar places, missing medicine often, difficulty finding words, "
        "and more repeated confusion than usual."
    ),
    "when to see a doctor": (
        "A doctor visit is a good idea when forgetfulness becomes frequent, safety is affected, or mood and confusion "
        "change noticeably over days or weeks."
    ),
}
WORD_RECALL_SETS = [
    ["apple", "river", "chair"],
    ["orange", "garden", "pillow"],
    ["mirror", "flower", "train"],
]
NUMBER_SEQUENCES = [
    {"challenge": "Continue this number pattern: 2, 4, 6, ?", "accepted": ["8"]},
    {"challenge": "Continue this number pattern: 5, 10, 15, ?", "accepted": ["20"]},
    {"challenge": "Continue this number pattern: 3, 6, 9, ?", "accepted": ["12"]},
]
MATCHING_PROMPTS = [
    {
        "challenge": "Matching game: Toothbrush goes with teeth. Shoes go with what?",
        "accepted": ["feet", "foot"],
    },
    {
        "challenge": "Matching game: Morning goes with breakfast. Night goes with what?",
        "accepted": ["sleep", "rest"],
    },
    {
        "challenge": "Matching game: Hospital goes with treatment. Home goes with what?",
        "accepted": ["family", "rest", "safety", "care"],
    },
]


def get_care_profile(user) -> CareProfile:
    """The signed-in user's care profile.

    Previously this returned a single global row (``pk=1``) shared by every
    account. Each user now owns theirs.
    """
    profile, _ = CareProfile.objects.get_or_create(user=user)
    return profile


def ensure_welcome_message(user) -> None:
    if ChatMessage.objects.filter(user=user, role=ChatMessage.Role.BOT).exists():
        return
    log_bot_message(
        user,
        (
            "Hello, I am your memory support companion. I can guide memory questions, set reminders, save doctor "
            "appointments, help with doctor follow-ups, and assist with saved navigation places through chat. "
            "Safety note: I support care routines only and I am not an official medical diagnosis tool."
        ),
        ChatMessage.Category.GENERAL,
    )


def log_bot_message(user, message: str, category: str) -> ChatMessage:
    return ChatMessage.objects.create(
        user=user,
        role=ChatMessage.Role.BOT,
        category=category,
        message=message,
    )


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def contains_any(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def set_pending_prompt(session, pending: dict) -> None:
    session[PENDING_SESSION_KEY] = pending
    session.modified = True


def pop_pending_prompt(session) -> dict | None:
    pending = session.get(PENDING_SESSION_KEY)
    if pending:
        session.pop(PENDING_SESSION_KEY, None)
        session.modified = True
    return pending


def current_date_answers() -> list[str]:
    today = timezone.localdate()
    return [
        today.strftime("%A").lower(),
        today.strftime("%B %d %Y").lower(),
        f"{today.strftime('%B').lower()} {today.day} {today.year}",
        today.isoformat(),
        today.strftime("%d/%m/%Y"),
        today.strftime("%m/%d/%Y"),
        str(today.day),
    ]


def create_alert(user, alert_type: str, message: str) -> None:
    if CareAlert.objects.filter(
        user=user, alert_type=alert_type, message=message, is_active=True
    ).exists():
        return
    CareAlert.objects.create(user=user, alert_type=alert_type, message=message)


def summarize_memory_score(user) -> dict:
    recent_results = list(
        MemoryTestResult.objects.filter(user=user).order_by("-created_at")[:10]
    )
    if not recent_results:
        return {"scaled_score": None, "label": "No memory score yet", "detail": "Complete a few memory questions to build a baseline."}

    total_score = sum(result.score for result in recent_results)
    scaled_score = round((total_score / len(recent_results)) * 10)
    if scaled_score >= 8:
        label = "Normal range"
    elif scaled_score >= 5:
        label = "Monitor closely"
    else:
        label = "Recommend doctor follow-up"

    detail = f"Recent memory score: {scaled_score}/10 based on {len(recent_results)} saved checks."
    return {"scaled_score": scaled_score, "label": label, "detail": detail}


def summarize_activity(user) -> str:
    memory = summarize_memory_score(user)
    parts = [memory["detail"]]
    games = list(CognitiveGameResult.objects.filter(user=user).order_by("-created_at")[:10])
    if games:
        wins = sum(1 for game in games if game.is_successful)
        best = max(game.score for game in games)
        parts.append(
            f"In your last {len(games)} memory games you did well on {wins}, and your best score was {best}."
        )
    else:
        parts.append("You have not played a memory game yet. You can start one from the Games page.")
    return " ".join(parts)


def monitor_user_message(user, profile: CareProfile, normalized_message: str) -> list[str]:
    notices = []
    current_user_message = ChatMessage.objects.filter(user=user, role=ChatMessage.Role.USER).order_by("-created_at").first()
    previous_user_messages = list(
        ChatMessage.objects.filter(user=user, role=ChatMessage.Role.USER)
        .exclude(pk=current_user_message.pk if current_user_message else None)
        .order_by("-created_at")
        .values_list("message", flat=True)[:3]
    )
    normalized_previous = [normalize_text(message) for message in previous_user_messages]
    if normalized_message and normalized_message in normalized_previous:
        profile.repeated_question_count += 1
        if profile.repeated_question_count >= 2:
            alert_message = (
                "Repeated questions have been noticed. A caregiver check-in may be helpful."
            )
            create_alert(user, CareAlert.AlertType.REPETITION, alert_message)
            notices.append(alert_message)

    if contains_any(normalized_message, FORGETFUL_PHRASES):
        profile.repeated_forgetfulness_count += 1
        if profile.repeated_forgetfulness_count >= profile.alert_threshold:
            alert_message = (
                "Repeated forgetfulness has been recorded. Please consider involving a family member or doctor."
            )
            create_alert(user, CareAlert.AlertType.MEMORY, alert_message)
            notices.append(alert_message)

    if contains_any(normalized_message, CONFUSION_PHRASES):
        profile.confusion_count += 1
        if profile.confusion_count >= 2:
            alert_message = (
                "Confusion has been mentioned more than once. It may be a good time to contact a caregiver or doctor."
            )
            create_alert(user, CareAlert.AlertType.CONFUSION, alert_message)
            notices.append(alert_message)

    if contains_any(normalized_message, LOW_MOOD_PHRASES):
        alert_message = "A low-mood check-in was noticed. Gentle support from family or a clinician may help."
        create_alert(user, CareAlert.AlertType.MOOD, alert_message)
        notices.append(alert_message)

    profile.save(
        update_fields=[
            "repeated_question_count",
            "repeated_forgetfulness_count",
            "confusion_count",
            "updated_at",
        ]
    )
    return notices


def start_orientation_prompt(session) -> str:
    set_pending_prompt(
        session,
        {
            "kind": "memory",
            "test_type": MemoryTestResult.TestType.ORIENTATION,
            "prompt": "What day is today?",
            "accepted_answers": current_date_answers(),
        },
    )
    return "Memory question: What day is today? You can answer with the weekday or today's date."


def start_word_recall_prompt(session, user) -> str:
    words = WORD_RECALL_SETS[MemoryTestResult.objects.filter(user=user).count() % len(WORD_RECALL_SETS)]
    set_pending_prompt(
        session,
        {
            "kind": "memory",
            "test_type": MemoryTestResult.TestType.WORD_RECALL,
            "prompt": "Please remember these 3 words and type them back in your next reply.",
            "accepted_answers": words,
        },
    )
    return f"Word recall exercise: please remember these 3 words and type them back next: {', '.join(words)}."


def start_recent_meal_prompt(session) -> str:
    set_pending_prompt(
        session,
        {
            "kind": "memory",
            "test_type": MemoryTestResult.TestType.RECENT_MEAL,
            "prompt": "What did you eat this morning?",
            "accepted_answers": [],
        },
    )
    return "Recent memory question: What did you eat this morning?"


def start_mood_check_prompt(session) -> str:
    set_pending_prompt(
        session,
        {
            "kind": "mood",
            "prompt": "How are you feeling today?",
        },
    )
    return "Mood check-in: how are you feeling today? You can mention calm, confused, sad, or anything else you want to share."


def start_doctor_check_prompt(session) -> str:
    set_pending_prompt(
        session,
        {
            "kind": "doctor",
            "prompt": "Did you visit the doctor recently?",
        },
    )
    return (
        "Doctor follow-up: did you visit the doctor recently? "
        "If yes, you can reply like 'Doctor: Dr Sharma; Advice: Daily walk; Next: 2026-05-02 10:30'."
    )


def parse_labeled_field(message: str, *labels: str) -> str:
    for label in labels:
        match = re.search(rf"{label}\s*:\s*([^;]+)", message, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def parse_scheduled_datetime(value: str, default_time: time = DEFAULT_REMINDER_TIME):
    value = value.replace(" :", ":").replace(": ", ":").strip()
    match = re.search(
        r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[ t]([0-9]{2}:[0-9]{2}))?",
        value,
        re.IGNORECASE,
    )
    if not match:
        return None
    date_part = match.group(1)
    time_part = match.group(2) or default_time.strftime("%H:%M")
    parsed = parse_datetime(f"{date_part}T{time_part}")
    if not parsed:
        try:
            parsed = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M")
        except ValueError:
            return None
    if timezone.is_naive(parsed):
        parsed = timezone.make_aware(parsed, timezone.get_current_timezone())
    return parsed


def parse_clock_time(value: str) -> time | None:
    cleaned = value.lower().replace(" :", ":").replace(": ", ":").strip()
    match = re.search(r"(\d{1,2})(?::(\d{1,2}))?\s*(am|pm)?", cleaned)
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)
    if meridiem:
        if hour == 12:
            hour = 0
        if meridiem == "pm":
            hour += 12
    if hour > 23 or minute > 59:
        return None
    return time(hour, minute)


def parse_natural_datetime(message: str, default_time: time = DEFAULT_REMINDER_TIME):
    lowered = message.lower().replace(" :", ":").replace(": ", ":")
    today = timezone.localdate()

    if "tomorrow" in lowered:
        date_value = today + timedelta(days=1)
        time_value = parse_clock_time(lowered) or default_time
        return timezone.make_aware(datetime.combine(date_value, time_value), timezone.get_current_timezone())

    if "today" in lowered:
        time_value = parse_clock_time(lowered) or default_time
        return timezone.make_aware(datetime.combine(today, time_value), timezone.get_current_timezone())

    iso_match = re.search(r"([0-9]{4}-[0-9]{2}-[0-9]{2}(?:\s+\d{1,2}(?::\d{1,2})?\s*(?:am|pm)?)?)", lowered)
    if iso_match:
        parsed = parse_scheduled_datetime(iso_match.group(1), default_time=default_time)
        if parsed:
            return parsed

    month_match = re.search(
        r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?(?:\s+at|\s+)?(\d{1,2}(?::\d{1,2})?\s*(?:am|pm)?)?",
        lowered,
    )
    if not month_match:
        return None

    month_name, day_text, year_text, time_text = month_match.groups()
    year_value = int(year_text) if year_text else today.year
    month_value = datetime.strptime(month_name, "%B").month
    day_value = int(day_text)
    time_value = parse_clock_time(time_text or "") or default_time
    try:
        parsed = datetime(year_value, month_value, day_value, time_value.hour, time_value.minute)
    except ValueError:
        return None
    return timezone.make_aware(parsed, timezone.get_current_timezone())


def infer_reminder_type(message: str) -> str:
    normalized = normalize_text(message)
    if "medicine" in normalized or "tablet" in normalized or "pill" in normalized:
        return Reminder.ReminderType.MEDICINE
    if "meal" in normalized or "lunch" in normalized or "dinner" in normalized or "breakfast" in normalized:
        return Reminder.ReminderType.MEAL
    if "sleep" in normalized or "bed" in normalized:
        return Reminder.ReminderType.SLEEP
    if "exercise" in normalized or "memory practice" in normalized:
        return Reminder.ReminderType.EXERCISE
    if "appointment" in normalized or "doctor" in normalized:
        return Reminder.ReminderType.APPOINTMENT
    return Reminder.ReminderType.ROUTINE


def get_time_window_for_datetime(scheduled_at) -> str:
    local_value = timezone.localtime(scheduled_at)
    if local_value.hour < 12:
        return Appointment.TimeWindow.MORNING
    if local_value.hour < 17:
        return Appointment.TimeWindow.AFTERNOON
    return Appointment.TimeWindow.EVENING


def get_available_doctor_names(profile: CareProfile) -> list[str]:
    names = []
    if profile.doctor_name:
        names.append(profile.doctor_name)
    names.extend(
        DoctorVisit.objects.filter(user=profile.user)
        .exclude(doctor_name="")
        .values_list("doctor_name", flat=True)
    )
    deduped = []
    seen = set()
    for name in names:
        normalized = name.strip()
        if not normalized or normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        deduped.append(normalized)
    return deduped


def is_appointment_slot_available(scheduled_at) -> bool:
    local_value = timezone.localtime(scheduled_at)
    return not Appointment.objects.filter(
        appointment_date=local_value.date(),
        appointment_time=local_value.time().replace(second=0, microsecond=0),
    ).exists()


def find_next_available_slot(start_at=None):
    current = timezone.localtime(start_at or timezone.now())
    for offset in range(0, 14):
        date_value = current.date() + timedelta(days=offset)
        for slot in DEFAULT_APPOINTMENT_SLOTS:
            candidate = timezone.make_aware(datetime.combine(date_value, slot), timezone.get_current_timezone())
            if candidate <= (start_at or timezone.now()):
                continue
            if is_appointment_slot_available(candidate):
                return candidate
    return None


def try_create_reminder_from_text(message: str, user):
    normalized = normalize_text(message)
    if not (
        normalized.startswith("reminder")
        or normalized.startswith("set reminder")
        or normalized.startswith("create reminder")
        or "set a reminder" in normalized
        or "set an reminder" in normalized
        or normalized.startswith("remind me")
    ):
        return None

    when_value = parse_labeled_field(message, "when", "at")
    scheduled_at = parse_scheduled_datetime(when_value) if when_value else parse_natural_datetime(message)
    if not scheduled_at:
        return (
            "Please tell me the reminder time more clearly. For example: 'set a reminder for April 26 2026 2:14 pm for medicine'.",
            ChatMessage.Category.REMINDER,
        )

    title = parse_labeled_field(message, "title")
    reminder_type = parse_labeled_field(message, "type")
    reminder_type = reminder_type.lower() if reminder_type else infer_reminder_type(message)
    notes = parse_labeled_field(message, "notes", "note")

    if reminder_type not in Reminder.ReminderType.values:
        reminder_type = infer_reminder_type(reminder_type)

    if not title:
        free_text = re.sub(r"^.*?reminder(?:\s+for)?", "", message, flags=re.IGNORECASE).strip(" ;,.")
        reminder_kind = reminder_type.replace("_", " ")
        title = free_text[:80] if free_text else f"{reminder_kind.title()} reminder"

    reminder = Reminder.objects.create(
        user=user,
        reminder_type=reminder_type,
        title=title,
        reminder_at=scheduled_at,
        notes=notes,
    )
    scheduled_label = timezone.localtime(reminder.reminder_at).strftime("%b %d, %Y at %I:%M %p")
    return (
        f"Reminder saved: {reminder.title} on {scheduled_label}. I will keep it in your reminder list so it is easy to check later.",
        ChatMessage.Category.REMINDER,
    )


def try_create_appointment_from_text(message: str, profile: CareProfile):
    normalized = normalize_text(message)
    if not (
        normalized.startswith("appointment")
        or normalized.startswith("set appointment")
        or normalized.startswith("book appointment")
        or normalized.startswith("schedule appointment")
        or "set an appointment" in normalized
        or "book me for" in normalized
    ):
        return None

    patient_name = parse_labeled_field(message, "appointment", "patient", "name")
    email = parse_labeled_field(message, "email")
    date_value = parse_labeled_field(message, "date")
    time_value = parse_labeled_field(message, "time")
    notes = parse_labeled_field(message, "notes", "note")

    scheduled_at = parse_scheduled_datetime(f"{date_value} {time_value}".strip()) if date_value else parse_natural_datetime(
        message,
        default_time=time(9, 0),
    )
    if not scheduled_at:
        return (
            "Please tell me the appointment time more clearly. For example: 'set an appointment for tomorrow 2pm'.",
            ChatMessage.Category.DOCTOR,
        )

    if not is_appointment_slot_available(scheduled_at):
        return (
            f"Sorry, {timezone.localtime(scheduled_at).strftime('%B %d, %Y at %I:%M %p')} is not available. "
            "Ask me 'when can I get next appointment' and I will suggest the next open slot.",
            ChatMessage.Category.DOCTOR,
        )

    if not patient_name:
        patient_name = profile.patient_name if profile.patient_name != "Patient" else "Patient"
    if not email:
        email = "pending@example.com"

    if not patient_name or not scheduled_at:
        return (
            "To save an appointment, reply like 'Appointment: Sita; Email: sita@example.com; Date: 2026-05-09; Time: 15:00; Notes: bring MRI report'.",
            ChatMessage.Category.DOCTOR,
        )

    appointment = Appointment.objects.create(
        user=profile.user,
        patient_name=patient_name,
        email=email,
        appointment_date=timezone.localtime(scheduled_at).date(),
        appointment_time=timezone.localtime(scheduled_at).time().replace(second=0, microsecond=0),
        time_window=get_time_window_for_datetime(scheduled_at),
        notes=notes,
    )
    Reminder.objects.create(
        user=profile.user,
        reminder_type=Reminder.ReminderType.APPOINTMENT,
        title=f"Doctor appointment for {appointment.patient_name}",
        reminder_at=scheduled_at,
        notes=appointment.notes,
    )
    if profile.patient_name == "Patient":
        profile.patient_name = patient_name
        profile.save(update_fields=["patient_name", "updated_at"])

    scheduled_label = timezone.localtime(scheduled_at).strftime("%b %d, %Y at %I:%M %p")
    return (
        f"Appointment saved for {appointment.patient_name} on {scheduled_label}. A matching appointment reminder was also added.",
        ChatMessage.Category.DOCTOR,
    )


def try_handle_navigation_request(message: str, profile: CareProfile):
    normalized = normalize_text(message)
    if not (
        normalized.startswith("navigate")
        or normalized.startswith("directions")
        or "navigate to" in normalized
        or "directions to" in normalized
    ):
        return None

    destination = parse_labeled_field(message, "navigate", "destination")
    destination = normalize_text(destination) if destination else normalized
    address = parse_labeled_field(message, "address")

    destination_map = {
        "home": ("home_address", "home"),
        "clinic": ("clinic_address", "clinic"),
        "hospital": ("hospital_address", "hospital"),
    }
    selected_key = next((key for key in destination_map if key in destination), "")
    if not selected_key:
        return (
            "For navigation help, reply like 'Navigate: clinic' or 'Navigate: hospital; Address: City Hospital, Kathmandu'.",
            ChatMessage.Category.LOCATION,
        )

    field_name, label = destination_map[selected_key]
    saved_address = getattr(profile, field_name)
    if address:
        setattr(profile, field_name, address)
        profile.save(update_fields=[field_name, "updated_at"])
        saved_address = address

    if not saved_address:
        return (
            f"I do not have a saved {label} address yet. Reply like 'Navigate: {label}; Address: full address here' and I will remember it.",
            ChatMessage.Category.LOCATION,
        )

    return (
        f"Navigation help for {label}: {saved_address}. If you need this place later, ask 'Navigate: {label}' again.",
        ChatMessage.Category.LOCATION,
    )


def try_answer_doctor_availability(message: str, profile: CareProfile):
    normalized = normalize_text(message)
    if "doctor" not in normalized or "available" not in normalized:
        return None
    doctors = get_available_doctor_names(profile)
    if not doctors:
        return (
            "Sorry, I do not have any available doctor list saved yet.",
            ChatMessage.Category.DOCTOR,
        )
    return (
        "Available doctors in your saved records: " + ", ".join(doctors) + ".",
        ChatMessage.Category.DOCTOR,
    )


def try_answer_next_appointment_availability(message: str):
    normalized = normalize_text(message)
    if "next appointment" not in normalized and "next available" not in normalized:
        return None
    next_slot = find_next_available_slot()
    if not next_slot:
        return ("Sorry, no appointment slot is available in the next two weeks.", ChatMessage.Category.DOCTOR)
    return (
        f"The next available appointment is {timezone.localtime(next_slot).strftime('%B %d, %Y at %I:%M %p')}.",
        ChatMessage.Category.DOCTOR,
    )


def start_number_sequence_game(session, user) -> str:
    choice = NUMBER_SEQUENCES[CognitiveGameResult.objects.filter(user=user).count() % len(NUMBER_SEQUENCES)]
    set_pending_prompt(
        session,
        {
            "kind": "game",
            "game_type": CognitiveGameResult.GameType.NUMBER_SEQUENCE,
            "prompt": choice["challenge"],
            "accepted_answers": choice["accepted"],
        },
    )
    return choice["challenge"]


def start_matching_game(session, user) -> str:
    choice = MATCHING_PROMPTS[CognitiveGameResult.objects.filter(user=user).count() % len(MATCHING_PROMPTS)]
    set_pending_prompt(
        session,
        {
            "kind": "game",
            "game_type": CognitiveGameResult.GameType.MATCHING,
            "prompt": choice["challenge"],
            "accepted_answers": choice["accepted"],
        },
    )
    return choice["challenge"]


def get_due_reminder_text(user) -> str:
    reminders = Reminder.objects.filter(user=user, is_completed=False).order_by("reminder_at")[:5]
    if not reminders:
        return (
            "There are no active reminders yet. You can save one by typing "
            "'Reminder: medicine; Title: Morning tablet; When: 2026-05-02 08:00'."
        )
    parts = [
        f"{reminder.title} on {timezone.localtime(reminder.reminder_at).strftime('%b %d at %I:%M %p')}"
        for reminder in reminders
    ]
    return "Upcoming reminders: " + "; ".join(parts) + "."


def get_upcoming_appointment_text(profile: CareProfile) -> str:
    appointment = Appointment.objects.filter(appointment_date__gte=timezone.localdate()).order_by(
        "appointment_date",
        "appointment_time",
        "time_window",
    ).first()
    if not appointment:
        return (
            "There is no upcoming doctor appointment saved yet. You can save one by typing "
            "'Appointment: Sita; Email: sita@example.com; Date: 2026-05-09; Time: 15:00'."
        )
    time_text = (
        appointment.appointment_time.strftime("%I:%M %p")
        if appointment.appointment_time
        else appointment.get_time_window_display()
    )
    doctor_name = profile.doctor_name or "the doctor"
    return (
        f"The next appointment is for {appointment.patient_name} on {appointment.appointment_date:%B %d, %Y} "
        f"at {time_text} with {doctor_name}."
    )


def get_doctor_followup_text(profile: CareProfile) -> str:
    latest_visit = DoctorVisit.objects.filter(user=profile.user).first()
    if latest_visit:
        next_checkup = (
            timezone.localtime(latest_visit.next_checkup).strftime("%b %d, %Y at %I:%M %p")
            if latest_visit.next_checkup
            else "not set"
        )
        advice = latest_visit.advice or "No advice note saved yet."
        return (
            f"Latest doctor log: {latest_visit.doctor_name} on {latest_visit.visit_date:%B %d, %Y}. "
            f"Advice: {advice} Next check-up: {next_checkup}."
        )

    if profile.doctor_name or profile.next_checkup or profile.doctor_advice:
        next_checkup = (
            timezone.localtime(profile.next_checkup).strftime("%b %d, %Y at %I:%M %p")
            if profile.next_checkup
            else "not set"
        )
        advice = profile.doctor_advice or "No doctor advice saved yet."
        doctor = profile.doctor_name or "Doctor name not saved"
        return f"Doctor information: {doctor}. Advice: {advice} Next check-up: {next_checkup}."

    return (
        "No doctor visit details are saved yet. You can reply like "
        "'Doctor: Dr Sharma; Advice: Daily walk; Next: 2026-05-02 10:30'."
    )


def get_contact_text(profile: CareProfile) -> str:
    items = []
    if profile.caregiver_name or profile.caregiver_contact:
        items.append(f"Caregiver: {profile.caregiver_name or 'Not named'} ({profile.caregiver_contact or 'no contact saved'})")
    if profile.family_contact_name or profile.family_contact:
        items.append(f"Family: {profile.family_contact_name or 'Not named'} ({profile.family_contact or 'no contact saved'})")
    if profile.doctor_name or profile.doctor_contact:
        items.append(f"Doctor: {profile.doctor_name or 'Not named'} ({profile.doctor_contact or 'no contact saved'})")
    if not items:
        return "Emergency contacts are not saved yet. Add caregiver, family, and doctor details in the care profile card."
    return "Emergency contacts: " + " | ".join(items)


def get_location_text(profile: CareProfile) -> str:
    items = []
    if profile.home_address:
        items.append(f"Home: {profile.home_address}")
    if profile.clinic_address:
        items.append(f"Clinic: {profile.clinic_address}")
    if profile.hospital_address:
        items.append(f"Hospital: {profile.hospital_address}")
    if not items:
        return "No saved locations yet. Add the home, clinic, or hospital addresses in the care profile section."
    return "Saved locations: " + " | ".join(items)


def parse_next_checkup_text(message: str):
    match = re.search(
        r"next\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[ t]([0-9]{2}:[0-9]{2}))?",
        message,
        re.IGNORECASE,
    )
    if not match:
        return None
    date_part = match.group(1)
    time_part = match.group(2) or "09:00"
    parsed = parse_datetime(f"{date_part}T{time_part}")
    if not parsed:
        try:
            parsed = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M")
        except ValueError:
            return None
    if timezone.is_naive(parsed):
        parsed = timezone.make_aware(parsed, timezone.get_current_timezone())
    return parsed


def evaluate_pending_prompt(message: str, pending: dict, profile: CareProfile) -> tuple[str, str]:
    normalized = normalize_text(message)
    if pending["kind"] == "memory":
        prompt = pending["prompt"]
        test_type = pending["test_type"]
        accepted_answers = pending.get("accepted_answers", [])
        is_correct = False
        feedback = ""

        if test_type == MemoryTestResult.TestType.WORD_RECALL:
            hits = sum(1 for word in accepted_answers if word in normalized.split())
            is_correct = hits >= 2
            feedback = (
                f"You recalled {hits} out of {len(accepted_answers)} words. "
                "Nice work keeping the memory exercise active."
                if is_correct
                else f"You recalled {hits} out of {len(accepted_answers)} words. Let's keep practicing gently."
            )
            expected_answer = ", ".join(accepted_answers)
        elif test_type == MemoryTestResult.TestType.RECENT_MEAL:
            is_correct = bool(normalized) and not contains_any(normalized, FORGETFUL_PHRASES)
            expected_answer = "Self-reported meal memory"
            feedback = (
                "Thank you. I saved that recent meal recall check."
                if is_correct
                else "It sounds like the meal was hard to remember. I saved that as a memory concern to monitor."
            )
        else:
            expected_answer = " / ".join(accepted_answers[:3])
            is_correct = any(answer in normalized for answer in accepted_answers)
            feedback = (
                "That matches today's orientation check. Well done."
                if is_correct
                else "That does not seem to match today's date. I saved it so the pattern can be monitored."
            )

        MemoryTestResult.objects.create(
            user=profile.user,
            test_type=test_type,
            prompt=prompt,
            expected_answer=expected_answer,
            user_answer=message.strip(),
            is_correct=is_correct,
            score=1 if is_correct else 0,
        )
        if not is_correct:
            profile.repeated_forgetfulness_count += 1
            profile.save(update_fields=["repeated_forgetfulness_count", "updated_at"])
            if profile.repeated_forgetfulness_count >= profile.alert_threshold:
                create_alert(
                    profile.user,
                    CareAlert.AlertType.MEMORY,
                    "Low memory-question scores have appeared several times. Please consider a caregiver or doctor follow-up.",
                )
        summary = summarize_memory_score(profile.user)
        return (
            f"{feedback} {summary['detail']} Status: {summary['label']}.",
            ChatMessage.Category.MEMORY,
        )

    if pending["kind"] == "mood":
        HealthNote.objects.create(
            user=profile.user,
            note_type=HealthNote.NoteType.MOOD,
            title="Mood check-in",
            details=message.strip(),
        )
        if contains_any(normalized, CONFUSION_PHRASES):
            create_alert(
                profile.user,
                CareAlert.AlertType.CONFUSION,
                "A mood check-in mentioned confusion. A caregiver follow-up may help.",
            )
        if contains_any(normalized, LOW_MOOD_PHRASES):
            create_alert(
                profile.user,
                CareAlert.AlertType.MOOD,
                "A mood check-in mentioned sadness or distress. Gentle support may be needed.",
            )
        return (
            "Thank you. I saved that mood check-in for the care history.",
            ChatMessage.Category.MOOD,
        )

    if pending["kind"] == "doctor":
        if normalized in {"no", "nope", "not yet"} or normalized.startswith("no "):
            HealthNote.objects.create(
                user=profile.user,
                note_type=HealthNote.NoteType.DOCTOR,
                title="Doctor follow-up pending",
                details=message.strip(),
            )
            return (
                "Understood. I saved that the doctor visit is still pending. Please use the appointment section if you want to schedule one.",
                ChatMessage.Category.DOCTOR,
            )

        doctor_match = re.search(r"doctor\s*:\s*([^;]+)", message, re.IGNORECASE)
        advice_match = re.search(r"advice\s*:\s*([^;]+)", message, re.IGNORECASE)
        doctor_name = (
            doctor_match.group(1).strip()
            if doctor_match
            else profile.doctor_name or "Doctor not specified"
        )
        advice = advice_match.group(1).strip() if advice_match else message.strip()
        next_checkup = parse_next_checkup_text(message)

        DoctorVisit.objects.create(
            user=profile.user,
            visit_date=timezone.localdate(),
            visited=True,
            doctor_name=doctor_name,
            advice=advice,
            next_checkup=next_checkup,
            notes=message.strip(),
        )
        profile.doctor_name = doctor_name
        profile.doctor_advice = advice
        if next_checkup:
            profile.next_checkup = next_checkup
        profile.save(update_fields=["doctor_name", "doctor_advice", "next_checkup", "updated_at"])

        next_checkup_text = (
            timezone.localtime(next_checkup).strftime("%b %d, %Y at %I:%M %p")
            if next_checkup
            else "not provided"
        )
        return (
            f"Doctor follow-up saved for {doctor_name}. Advice noted: {advice}. Next check-up: {next_checkup_text}.",
            ChatMessage.Category.DOCTOR,
        )

    accepted_answers = pending.get("accepted_answers", [])
    is_successful = any(answer in normalized for answer in accepted_answers)
    CognitiveGameResult.objects.create(
        user=profile.user,
        game_type=pending["game_type"],
        challenge=pending["prompt"],
        user_response=message.strip(),
        is_successful=is_successful,
        score=1 if is_successful else 0,
    )
    response = (
        "Correct. That was a nice cognitive warm-up."
        if is_successful
        else "Not quite, but that is okay. The goal is gentle practice, not pressure."
    )
    return (f"{response} You can try another game any time.", ChatMessage.Category.GAME)


GREETING_WORDS = (
    "hi", "hey", "hello", "yo", "sup", "wassup", "whats up", "what's up",
    "howdy", "good morning", "good afternoon", "good evening",
)
THANKS_WORDS = ("thank you", "thankyou", "thanks", "cheers", "appreciate it")
HELP_EXACT = ("help", "help me", "menu", "options", "commands")
HELP_PHRASES = (
    "what can you do", "what can i ask", "what do you do", "how do you work",
    "how does this work", "what can i say", "what are my options",
)
IDENTITY_WORDS = ("who are you", "what are you", "your name")

CAPABILITY_LIST = (
    "Here is what I can do:\n"
    "- Set and check reminders (medicine, meals, routines)\n"
    "- Save and look up doctor appointments and follow-ups\n"
    "- Start a quick memory game or memory check\n"
    "- Tell you your caregiver or clinic contact details\n"
    "- Answer general questions about memory and dementia care\n"
    "Just tell me in your own words, for example \"remind me to take my tablets at 8 pm\"."
)


def answer_smalltalk(normalized_message: str) -> str | None:
    if normalized_message in HELP_EXACT or contains_any(normalized_message, HELP_PHRASES):
        return CAPABILITY_LIST
    if contains_any(normalized_message, IDENTITY_WORDS):
        return (
            "I am your NeuroFuse memory assistant. I help with everyday reminders, appointments, "
            "doctor follow-ups, and memory practice. I am a support tool, not a medical diagnosis."
        )
    if contains_any(normalized_message, THANKS_WORDS):
        return "You are welcome. I am here whenever you need me."
    words = normalized_message.split()
    if len(words) <= 4 and any(
        normalized_message == word or normalized_message.startswith(word + " ") for word in GREETING_WORDS
    ):
        return (
            "Hello. How can I help today? I can set a reminder, check your appointments, "
            "or start a short memory game."
        )
    return None


def answer_faq(normalized_message: str) -> str | None:
    for question, answer in FAQ_RESPONSES.items():
        if question in normalized_message:
            return answer
    if "alzheimer" in normalized_message:
        return FAQ_RESPONSES["what is alzheimer"]
    if "symptom" in normalized_message:
        return FAQ_RESPONSES["early symptoms"]
    if "warning" in normalized_message or "sign" in normalized_message:
        return FAQ_RESPONSES["warning signs"]
    if "doctor" in normalized_message and "when" in normalized_message:
        return FAQ_RESPONSES["when to see a doctor"]
    return None


def handle_quick_action(action: str, session, user) -> tuple[str, str]:
    profile = get_care_profile(user)
    if action == "orientation":
        return start_orientation_prompt(session), ChatMessage.Category.MEMORY
    if action == "word_recall":
        return start_word_recall_prompt(session, user), ChatMessage.Category.MEMORY
    if action == "meal_recall":
        return start_recent_meal_prompt(session), ChatMessage.Category.MEMORY
    if action == "mood_check":
        return start_mood_check_prompt(session), ChatMessage.Category.MOOD
    if action == "number_game":
        return start_number_sequence_game(session, user), ChatMessage.Category.GAME
    if action == "matching_game":
        return start_matching_game(session, user), ChatMessage.Category.GAME
    if action == "show_reminders":
        return get_due_reminder_text(user), ChatMessage.Category.REMINDER
    if action == "reminder_help":
        return (
            "You can say things like 'set a reminder for April 26 2026 2:14 pm for medicine' or 'remind me tomorrow at 2 pm to drink water'.",
            ChatMessage.Category.REMINDER,
        )
    if action == "appointment_help":
        return (
            "You can say 'set an appointment for tomorrow 2pm'. If that time is taken, I will tell you it is not available.",
            ChatMessage.Category.DOCTOR,
        )
    if action == "doctor_checkin":
        return start_doctor_check_prompt(session), ChatMessage.Category.DOCTOR
    if action == "navigation_help":
        return (
            "For navigation help, reply like 'Navigate: home', 'Navigate: clinic', or 'Navigate: hospital; Address: City Hospital, Kathmandu'.",
            ChatMessage.Category.LOCATION,
        )
    if action == "doctor_followup":
        return get_doctor_followup_text(profile), ChatMessage.Category.DOCTOR
    if action == "contacts":
        return get_contact_text(profile), ChatMessage.Category.EMERGENCY
    if action == "locations":
        return get_location_text(profile), ChatMessage.Category.LOCATION
    if action == "morning_checkin":
        reminder_text = get_due_reminder_text(user)
        summary = summarize_memory_score(user)
        message = (
            "Good morning. Please remember your medicine, meals, sleep routine, and one short memory exercise today. "
            f"{reminder_text} {summary['detail']}"
        )
        return message, ChatMessage.Category.GENERAL
    return (
        "I can help with reminders, appointments, doctor follow-ups, navigation help, and memory checks.",
        ChatMessage.Category.GENERAL,
    )


def handle_chat_message(message: str, session, user) -> tuple[str, str]:
    profile = get_care_profile(user)
    normalized_message = normalize_text(message)
    concern_score = int(
        contains_any(normalized_message, FORGETFUL_PHRASES)
        or contains_any(normalized_message, CONFUSION_PHRASES)
        or contains_any(normalized_message, LOW_MOOD_PHRASES)
    )
    ChatMessage.objects.create(
        user=user,
        role=ChatMessage.Role.USER,
        category=ChatMessage.Category.GENERAL,
        message=message.strip(),
        concern_score=concern_score,
    )
    notices = monitor_user_message(user, profile, normalized_message)

    pending = pop_pending_prompt(session)
    if pending:
        response, category = evaluate_pending_prompt(message, pending, profile)
    else:
        reminder_response = try_create_reminder_from_text(message, user)
        appointment_response = try_create_appointment_from_text(message, profile)
        navigation_response = try_handle_navigation_request(message, profile)
        doctor_availability_response = try_answer_doctor_availability(message, profile)
        next_appointment_response = try_answer_next_appointment_availability(message)
        smalltalk_answer = answer_smalltalk(normalized_message)
        faq_answer = answer_faq(normalized_message)
        if reminder_response:
            response, category = reminder_response
        elif appointment_response:
            response, category = appointment_response
        elif navigation_response:
            response, category = navigation_response
        elif doctor_availability_response:
            response, category = doctor_availability_response
        elif next_appointment_response:
            response, category = next_appointment_response
        elif smalltalk_answer:
            response, category = smalltalk_answer, ChatMessage.Category.GENERAL
        elif faq_answer:
            response, category = faq_answer, ChatMessage.Category.FAQ
        elif contains_any(
            normalized_message,
            ("how am i doing", "my progress", "my scores", "my score", "game scores", "how are my games"),
        ):
            response, category = summarize_activity(user), ChatMessage.Category.MEMORY
        elif "memory test" in normalized_message or "test my memory" in normalized_message:
            response, category = start_word_recall_prompt(session, user), ChatMessage.Category.MEMORY
        elif "orientation check" in normalized_message or "what day is today" in normalized_message:
            response, category = start_orientation_prompt(session), ChatMessage.Category.MEMORY
        elif "meal recall" in normalized_message or "recall my meal" in normalized_message:
            response, category = start_recent_meal_prompt(session), ChatMessage.Category.MEMORY
        elif "mood check" in normalized_message or "check my mood" in normalized_message:
            response, category = start_mood_check_prompt(session), ChatMessage.Category.MOOD
        elif "word recall" in normalized_message or "recall game" in normalized_message:
            response, category = start_word_recall_prompt(session, user), ChatMessage.Category.MEMORY
        elif "number sequence" in normalized_message:
            response, category = start_number_sequence_game(session, user), ChatMessage.Category.GAME
        elif "matching game" in normalized_message:
            response, category = start_matching_game(session, user), ChatMessage.Category.GAME
        elif "play a game" in normalized_message or "start a game" in normalized_message:
            response, category = start_number_sequence_game(session, user), ChatMessage.Category.GAME
        elif "my reminders" in normalized_message or "due reminder" in normalized_message:
            response, category = get_due_reminder_text(user), ChatMessage.Category.REMINDER
        elif "my appointment" in normalized_message or "next appointment" in normalized_message:
            response, category = get_upcoming_appointment_text(profile), ChatMessage.Category.DOCTOR
        elif "doctor advised" in normalized_message or "doctor advice" in normalized_message or "visited the doctor" in normalized_message:
            response, category = get_doctor_followup_text(profile), ChatMessage.Category.DOCTOR
        elif "caregiver contact" in normalized_message or "family contact" in normalized_message or "emergency contact" in normalized_message:
            response, category = get_contact_text(profile), ChatMessage.Category.EMERGENCY
        elif "hospital address" in normalized_message or "clinic address" in normalized_message or "where is home" in normalized_message:
            response, category = get_location_text(profile), ChatMessage.Category.LOCATION
        else:
            retrieved = answer_patient(user, message)
            if retrieved:
                response, category = retrieved, ChatMessage.Category.FAQ
            else:
                response = (
                    "I did not quite catch that. I can help with reminders, appointments, doctor "
                    "follow-ups, and memory activities. Try \"set a reminder for tomorrow at 2 pm\" "
                    "or \"when is my next appointment\", or say \"help\" to see everything I can do."
                )
                category = ChatMessage.Category.GENERAL

    if notices:
        response = f"{response} Alert note: {' '.join(notices)}"
    log_bot_message(user, response, category)
    return response, category
