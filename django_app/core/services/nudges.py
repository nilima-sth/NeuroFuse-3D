"""Gentle, non-clinical prompts for a patient's dashboard."""

from datetime import timedelta

from django.urls import reverse
from django.utils import timezone

from ..models import Appointment, CognitiveGameResult, Reminder, WellnessEntry


def build_nudges(user):
    now = timezone.now()
    today = timezone.localdate()
    nudges = []

    overdue = Reminder.objects.filter(
        user=user, is_completed=False, reminder_at__lte=now
    ).count()
    if overdue:
        nudges.append({
            "icon": "fa-bell",
            "text": f"{overdue} reminder{'s' if overdue != 1 else ''} still waiting for you.",
            "url": reverse("reminders"),
        })

    tomorrow = today + timedelta(days=1)
    appointment = (
        Appointment.objects.filter(user=user, appointment_date=tomorrow)
        .order_by("appointment_time")
        .first()
    )
    if appointment:
        nudges.append({
            "icon": "fa-calendar-check",
            "text": f"You have an appointment tomorrow ({appointment.get_time_window_display()}).",
            "url": reverse("appointments"),
        })

    if not WellnessEntry.objects.filter(user=user, entry_date=today).exists():
        nudges.append({
            "icon": "fa-heart-pulse",
            "text": "A quick wellness check-in helps track how you feel day to day.",
            "url": reverse("wellness"),
        })

    last_game = CognitiveGameResult.objects.filter(user=user).first()
    if last_game is None or last_game.created_at < now - timedelta(days=3):
        nudges.append({
            "icon": "fa-puzzle-piece",
            "text": "It has been a few days since your last memory activity.",
            "url": reverse("games"),
        })

    return nudges[:3]
