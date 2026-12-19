from datetime import timedelta

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import CognitiveGameResult, Reminder
from .services.nudges import build_nudges
from .test_factories import make_doctor, make_patient, make_user


class NudgeTests(TestCase):
    def setUp(self):
        self.user = make_user("nudge-user@example.com")

    def test_overdue_reminder_and_stale_games_produce_nudges(self):
        Reminder.objects.create(
            user=self.user,
            reminder_type=Reminder.ReminderType.MEDICINE,
            title="Morning tablets",
            reminder_at=timezone.now() - timedelta(hours=2),
        )
        nudges = build_nudges(self.user)
        texts = " ".join(item["text"] for item in nudges)
        self.assertIn("reminder", texts.lower())
        self.assertIn("memory activity", texts.lower())

    def test_recent_game_suppresses_the_game_nudge(self):
        CognitiveGameResult.objects.create(
            user=self.user,
            game_type=CognitiveGameResult.GameType.MATCHING,
            challenge="pairs",
            score=5,
            is_successful=True,
        )
        texts = " ".join(item["text"] for item in build_nudges(self.user))
        self.assertNotIn("memory activity", texts.lower())


class DoctorSeesGameScoresTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("scores-doctor@example.com")
        self.account = make_user("linked-patient@example.com")
        self.patient = make_patient(self.doctor, name="Linked Patient")
        self.patient.user = self.account
        self.patient.save(update_fields=["user"])
        CognitiveGameResult.objects.create(
            user=self.account,
            game_type=CognitiveGameResult.GameType.NUMBER_SEQUENCE,
            challenge="2 4 6 ?",
            score=9,
            is_successful=True,
        )
        self.client.force_login(self.doctor)

    def test_patient_detail_shows_game_history(self):
        response = self.client.get(reverse("patient_detail", args=[self.patient.id]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Cognitive activity")
        self.assertContains(response, "Number Sequence")

    def test_unlinked_patient_shows_placeholder(self):
        unlinked = make_patient(self.doctor, name="No Account")
        response = self.client.get(reverse("patient_detail", args=[unlinked.id]))
        self.assertContains(response, "not linked to a patient app account")
