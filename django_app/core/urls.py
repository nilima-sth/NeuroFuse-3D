from django.contrib.auth import views as auth_views
from django.urls import path, reverse_lazy

from . import views
from .voice_biomarker_views import voice_biomarker_assessments

urlpatterns = [
    path("", views.home, name="home"),
    path("login/", views.login_view, name="login"),
    path("signup/", views.signup_view, name="signup"),
    path("logout/", views.logout_view, name="logout"),
    path("profile/", views.account_profile, name="account_profile"),
    path("profile/photo/", views.profile_photo, name="own_profile_photo"),
    path("profile/photo/<int:user_id>/", views.profile_photo, name="profile_photo"),
    path(
        "password-reset/",
        auth_views.PasswordResetView.as_view(
            template_name="registration/password_reset_form.html",
            email_template_name="registration/password_reset_email.txt",
            subject_template_name="registration/password_reset_subject.txt",
            success_url=reverse_lazy("password_reset_done"),
        ),
        name="password_reset",
    ),
    path(
        "password-reset/done/",
        auth_views.PasswordResetDoneView.as_view(
            template_name="registration/password_reset_done.html"
        ),
        name="password_reset_done",
    ),
    path(
        "password-reset/<uidb64>/<token>/",
        auth_views.PasswordResetConfirmView.as_view(
            template_name="registration/password_reset_confirm.html",
            success_url=reverse_lazy("password_reset_complete"),
        ),
        name="password_reset_confirm",
    ),
    path(
        "password-reset/complete/",
        auth_views.PasswordResetCompleteView.as_view(
            template_name="registration/password_reset_complete.html"
        ),
        name="password_reset_complete",
    ),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("screening/", views.screening_overview, name="screening_overview"),
    path("screening/mri/", views.screening_mri, name="screening_mri"),
    path("screening/voice/", views.screening_voice, name="screening_voice"),
    path("screening/processing/", views.screening_processing, name="screening_processing"),
    path("screening/review/", views.screening_review_queue, name="screening_review_queue"),
    path("patient-dashboard/", views.patient_dashboard, name="patient_dashboard"),
    path("patient-reports/", views.patient_reports, name="patient_reports"),
    path("patient-reports/<int:report_id>/", views.patient_report_detail, name="patient_report_detail"),
    path("patients/", views.patient_list, name="patient_list"),
    path("patients/new/", views.patient_create, name="patient_create"),
    path("patients/<int:patient_id>/", views.patient_detail, name="patient_detail"),
    path("patients/<int:patient_id>/edit/", views.patient_edit, name="patient_edit"),
    path("patients/<int:patient_id>/timeline/", views.patient_detail, name="patient_timeline"),
    path("patients/<int:patient_id>/voice-biomarkers/", voice_biomarker_assessments, name="voice_biomarker_assessments"),
    path("patients/<int:patient_id>/cognitive/new/", views.cognitive_assessment_create, name="cognitive_assessment_create"),
    path("patients/<int:patient_id>/reports/new/", views.report_create, name="report_create"),
    path("reports/", views.clinical_reports, name="clinical_reports"),
    path("reports/<int:report_id>/", views.report_detail, name="report_detail"),
    path("reports/<int:report_id>/pdf/", views.report_pdf, name="report_pdf"),
    path("reports/<int:report_id>/sign/", views.report_sign, name="report_sign"),
    path("analytics/", views.clinical_analytics, name="clinical_analytics"),
    path("schedule/", views.doctor_schedule, name="doctor_schedule"),
    path(
        "schedule/<int:appointment_id>/status/",
        views.appointment_status_update,
        name="appointment_status_update",
    ),
    path("reminders/", views.reminders, name="reminders"),
    path("reminders/<int:reminder_id>/toggle/", views.reminder_toggle, name="reminder_toggle"),
    path("reminders/due/", views.reminders_due, name="reminders_due"),
    path("appointments/", views.appointments, name="appointments"),
    path("wellness/", views.wellness, name="wellness"),
    path("games/", views.games, name="games"),
    path("games/play/", views.game_play, name="game_play"),
    path("xgboost-screening/", views.xgboost_screening, name="xgboost_screening"),
    path(
        "xgboost-screening/validate-voice/",
        views.validate_voice_sample,
        name="validate_voice_sample",
    ),
    path("test/", views.voice_test, name="voice_test"),
    path("mri-analysis/", views.mri_analysis, name="mri_analysis"),
    path("mri-analysis/scan-clinical/", views.mri_scan_clinical_context, name="mri_scan_clinical_context"),
    path("mri-analysis/<int:case_id>/", views.mri_case_detail, name="mri_case_detail"),
    path("mri-analysis/<int:case_id>/status/", views.mri_case_status, name="mri_case_status"),
    path("mri-analysis/pending/", views.mri_pending_cases, name="mri_pending_cases"),
    path(
        "model-runs/<int:run_id>/patient-release/",
        views.model_run_patient_release,
        name="model_run_patient_release",
    ),
    path(
        "mri-analysis/patient/<int:patient_id>/clinical/",
        views.mri_patient_clinical_context,
        name="mri_patient_clinical_context",
    ),
    path(
        "test/patient/<int:patient_id>/clinical/",
        views.voice_patient_clinical_context,
        name="voice_patient_clinical_context",
    ),
    path("protected-media/<path:path>", views.protected_media, name="protected_media"),
    path("games/result/", views.save_game_result, name="save_game_result"),
]
