from unittest import skip
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from .chatbot import handle_chat_message
from .models import ChatMessage, HealthNote, MRICase
from .services import retrieval
from .services.assistant import CARE_GUIDE_NOTE, answer_clinician, answer_patient
from .test_factories import make_doctor, make_patient, make_user


class RetrievalTests(TestCase):
    def test_empty_query_or_corpus_returns_nothing(self):
        docs = [retrieval.Document("Sleep", "Keep a regular bedtime", "guide")]
        self.assertEqual(retrieval.search("", docs), [])
        self.assertEqual(retrieval.search("bedtime", []), [])

    def test_best_overlap_ranks_first(self):
        docs = [
            retrieval.Document("Sleep", "Keep a regular bedtime and avoid caffeine", "guide"),
            retrieval.Document("Meals", "Eat regular meals and drink water", "guide"),
        ]
        matches = retrieval.search("how do I sleep better at bedtime", docs)
        self.assertTrue(matches)
        self.assertEqual(matches[0].document.title, "Sleep")


class PatientAnswerTests(TestCase):
    def setUp(self):
        self.user = make_user("patient-assistant@example.com")

    def test_care_guide_answer_carries_the_disclaimer(self):
        answer = answer_patient(self.user, "what are the early warning signs of alzheimer")
        self.assertIsNotNone(answer)
        self.assertIn("Source:", answer)
        self.assertIn(CARE_GUIDE_NOTE, answer)

    def test_unrelated_question_returns_none(self):
        self.assertIsNone(answer_patient(self.user, "zqxwv plugh frobnicate"))

    def test_own_health_note_is_searchable(self):
        HealthNote.objects.create(
            user=self.user,
            note_type=HealthNote.NoteType.DAILY,
            title="Garden watering routine",
            details="Water the tomato plants in the back garden every morning at seven.",
        )
        answer = answer_patient(self.user, "when do I water the tomato plants in the garden")
        self.assertIn("tomato plants", answer)

    def test_another_users_note_is_not_exposed(self):
        other = make_user("other-patient@example.com")
        HealthNote.objects.create(
            user=other,
            note_type=HealthNote.NoteType.DAILY,
            title="Private passcode note",
            details="The spare key cupboard passcode is nine four one two.",
        )
        answer = answer_patient(self.user, "what is the spare key cupboard passcode")
        self.assertNotIn("nine four one two", answer or "")

    def test_chat_fallback_uses_retrieval(self):
        response, category = handle_chat_message(
            "how can I keep taking my medication on time", self.client.session, self.user
        )
        self.assertEqual(category, ChatMessage.Category.FAQ)
        self.assertIn("pill organiser", response)

    def test_greetings_and_help_are_conversational(self):
        for greeting in ("hi", "whats up", "hello there"):
            response, _ = handle_chat_message(greeting, self.client.session, self.user)
            self.assertIn("How can I help", response)
        response, _ = handle_chat_message("help", self.client.session, self.user)
        self.assertIn("Set and check reminders", response)

    def test_vague_message_does_not_return_a_random_care_article(self):
        response, _ = handle_chat_message("tell me a joke", self.client.session, self.user)
        self.assertIn("did not quite catch that", response)
        self.assertNotIn("Source:", response)

    def test_local_model_answer_is_used_when_available(self):
        with patch("core.services.assistant.llm.reply", return_value="A calm evening routine can help with that."):
            answer = answer_patient(self.user, "why do I get confused in the evening")
        self.assertEqual(answer, "A calm evening routine can help with that.")

    def test_assistant_falls_back_when_model_unavailable(self):
        with patch("core.services.assistant.llm.reply", return_value=None):
            answer = answer_patient(self.user, "what are the early warning signs of alzheimer")
        self.assertIn("Source:", answer)


class ClinicianAnswerTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("assistant-doctor@example.com")
        self.patient = make_patient(self.doctor, name="Rita Sharma", stage="early_impairment")
        self.other_doctor = make_doctor("assistant-doctor-2@example.com")
        self.other_patient = make_patient(self.other_doctor, name="Hidden Person")

    def test_answers_from_own_patient_records(self):
        answer = answer_clinician(self.doctor, "which patient is at the early impairment stage")
        self.assertIn("Rita Sharma", answer)

    def test_mri_findings_are_searchable(self):
        MRICase.objects.create(
            scan_reference="SCAN-TEST-1",
            scan_date="2026-08-01",
            patient=self.patient,
            findings_summary="Mild hippocampal atrophy noted on the left side.",
        )
        answer = answer_clinician(self.doctor, "what did the MRI show for Rita Sharma")
        self.assertIn("hippocampal atrophy", answer)

    def test_other_doctors_patients_are_not_visible(self):
        answer = answer_clinician(self.doctor, "tell me about Hidden Person")
        self.assertNotIn("Hidden Person", answer or "")

    def test_stage_roll_call_lists_every_matching_patient(self):
        make_patient(self.doctor, name="Second Early", stage="early_impairment")
        answer = answer_clinician(self.doctor, "which patients are at early impairment")
        self.assertIn("Rita Sharma", answer)
        self.assertIn("Second Early", answer)
        self.assertIn("2 patient", answer)

    def test_greeting_returns_the_welcome(self):
        self.assertIn("patient records", answer_clinician(self.doctor, "hi"))
        self.assertIn("patient records", answer_clinician(self.doctor, "wassup"))


@skip("Clinician assistant page was intentionally retired; AssistantRemovedTests asserts its absence")
class ClinicalAssistantViewTests(TestCase):
    def setUp(self):
        self.doctor = make_doctor("assistant-view-doctor@example.com")
        make_patient(self.doctor, name="Case One", stage="moderate_severe")
        self.client.force_login(self.doctor)

    def test_get_renders_chat_markup(self):
        response = self.client.get(reverse("clinical_assistant"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "nf-chat__log")
        self.assertContains(response, "data-chat-form")

    def test_post_records_question_and_answer(self):
        response = self.client.post(
            reverse("clinical_assistant"), {"question": "who is at the moderate severe stage"}
        )
        self.assertRedirects(response, reverse("clinical_assistant"))
        roles = list(
            ChatMessage.objects.filter(user=self.doctor).order_by("id").values_list("role", flat=True)
        )
        self.assertEqual(roles, [ChatMessage.Role.USER, ChatMessage.Role.BOT])

    def test_ajax_post_returns_json_answer(self):
        response = self.client.post(
            reverse("clinical_assistant"),
            {"question": "who is at the moderate severe stage"},
            HTTP_X_REQUESTED_WITH="XMLHttpRequest",
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertIn("Case One", data["answer"])

    def test_patient_cannot_open_clinical_assistant(self):
        self.client.logout()
        self.client.force_login(make_user("nosey-patient@example.com"))
        response = self.client.get(reverse("clinical_assistant"))
        self.assertEqual(response.status_code, 403)

    def test_history_is_scoped_to_clinical_messages(self):
        ChatMessage.objects.create(
            user=self.doctor,
            role=ChatMessage.Role.BOT,
            category=ChatMessage.Category.GENERAL,
            message="Leftover patient-assistant welcome text",
        )
        self.client.post(reverse("clinical_assistant"), {"question": "who is at the moderate severe stage"})
        response = self.client.get(reverse("clinical_assistant"))
        self.assertNotContains(response, "Leftover patient-assistant welcome text")
        self.assertContains(response, "moderate severe stage")
