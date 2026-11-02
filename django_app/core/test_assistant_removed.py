from django.test import TestCase
from django.urls import reverse

from .test_factories import make_doctor, make_user


class AssistantRemovedTests(TestCase):
    def test_former_assistant_pages_and_actions_are_unavailable(self):
        self.client.force_login(make_doctor("removed-assistant@example.com"))
        paths = [
            "/clinical-assistant/",
            "/memory-assistant/",
            "/memory-assistant/state/",
            "/memory-assistant/message/",
            "/memory-assistant/action/",
            "/memory-assistant/profile/",
            "/memory-assistant/reminders/",
            "/memory-assistant/reminders/1/toggle/",
            "/memory-assistant/appointments/",
            "/memory-assistant/doctor-visits/",
            "/memory-assistant/health-notes/",
            "/memory-assistant/alerts/1/resolve/",
        ]
        for path in paths:
            for method in [self.client.get, self.client.post]:
                with self.subTest(path=path, method=method.__name__):
                    self.assertEqual(method(path).status_code, 404)

    def test_dashboards_have_no_assistant_links_or_widget(self):
        accounts = [
            (make_doctor("assistant-free-doctor@example.com"), "dashboard"),
            (make_user("assistant-free-patient@example.com"), "patient_dashboard"),
        ]
        for user, page in accounts:
            with self.subTest(page=page):
                self.client.force_login(user)
                response = self.client.get(reverse(page))
                self.assertEqual(response.status_code, 200)
                for marker in [
                    "/clinical-assistant/",
                    "/memory-assistant/",
                    "data-memory-assistant-root",
                    "memory_assistant.js",
                ]:
                    self.assertNotContains(response, marker)
        for page in ["reminders", "games", "appointments", "wellness"]:
            with self.subTest(page=page):
                self.assertEqual(self.client.get(reverse(page)).status_code, 200)
