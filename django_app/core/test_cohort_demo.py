from django.test import TestCase
from core.models import VoiceScreening
from core.test_factories import make_doctor, make_patient

class CohortDemoTests(TestCase):
    def setUp(self):
        self.u = make_doctor("c@example.com", password="Pw!23456xyz")
        self.patient = make_patient(self.u, "Cohort Patient")
        self.client.force_login(self.u)

    def test_picker_renders(self):
        r=self.client.get("/test/")
        self.assertContains(r,"Score an evaluation case")
        self.assertContains(r,"id_cohort_case")

    def test_scores_case_and_persists(self):
        from ml.voice.cohort import CohortUnavailable, list_cohort_cases
        try:
            list_cohort_cases()
        except CohortUnavailable:
            self.skipTest("Restricted voice cohort CSVs are not present in this checkout")
        r=self.client.post(
            "/test/", {"cohort_case": "1", "patient": self.patient.pk}, follow=True,
        )
        self.assertEqual(r.status_code,200)
        self.assertContains(r,"Cohort ground truth")
        self.assertContains(r,"85.42%")
        self.assertEqual(VoiceScreening.objects.filter(user=self.u).count(),1)

    def test_bad_case_rejected(self):
        r=self.client.post("/test/",{"cohort_case":"9999"})
        self.assertEqual(VoiceScreening.objects.count(),0)

    def test_all_48_cases_and_accuracy(self):
        from ml.voice.cohort import CohortUnavailable, list_cohort_cases, predict_cohort_case
        try:
            cases=list_cohort_cases()
        except CohortUnavailable:
            self.skipTest("Restricted voice cohort CSVs are not present in this checkout")
        self.assertEqual(len(cases),48)
        ok=sum(predict_cohort_case(c["case_id"])["correct"] for c in cases)
        self.assertEqual(ok,41)  # 41/48 = 85.42%


class LiveCaptureDisabledTests(TestCase):
    def setUp(self):
        self.u = make_doctor("l@example.com", password="Pw!23456xyz")
        self.patient = make_patient(self.u, "Live Capture Patient")
        self.client.force_login(self.u)

    def test_recorder_and_upload_are_absent(self):
        r = self.client.get("/test/")
        self.assertNotContains(r, "nf-recorder-controls")
        self.assertNotContains(r, "Picture description prompt")
        self.assertNotContains(r, "Upload an existing recording")
        self.assertContains(r, "Score an evaluation case")

    def test_live_post_is_refused(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        wav = SimpleUploadedFile("a.wav", b"RIFF0000WAVEfmt ", content_type="audio/wav")
        r = self.client.post(
            "/test/", {"voice_sample": wav, "patient": self.patient.pk},
        )
        self.assertEqual(VoiceScreening.objects.count(), 0)
        self.assertContains(r, "Live voice capture is disabled")
