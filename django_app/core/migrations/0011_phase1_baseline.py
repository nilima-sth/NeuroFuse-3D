import uuid

import django.db.models.deletion
import django.utils.timezone
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("core", "0010_reminder_recurrence")]

    operations = [
        migrations.AddField(
            model_name="mricase",
            name="patient",
            field=models.ForeignKey(
                blank=True,
                help_text="The patient record assessed by this scan.",
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="mri_cases",
                to="core.patient",
            ),
        ),
        migrations.AddConstraint(
            model_name="appointment",
            constraint=models.UniqueConstraint(
                condition=models.Q(
                    ("doctor__isnull", False),
                    ("status__in", ["pending", "confirmed"]),
                ),
                fields=("doctor", "appointment_date", "time_window"),
                name="unique_active_doctor_date_window",
            ),
        ),
        migrations.CreateModel(
            name="InferenceJob",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("job_type", models.CharField(choices=[("mri", "MRI inference")], max_length=20)),
                ("status", models.CharField(choices=[("queued", "Queued"), ("running", "Running"), ("succeeded", "Succeeded"), ("failed", "Failed")], default="queued", max_length=20)),
                ("attempts", models.PositiveSmallIntegerField(default=0)),
                ("max_attempts", models.PositiveSmallIntegerField(default=3)),
                ("available_at", models.DateTimeField(default=django.utils.timezone.now)),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("finished_at", models.DateTimeField(blank=True, null=True)),
                ("error_code", models.CharField(blank=True, max_length=60)),
                ("error_message", models.CharField(blank=True, max_length=255)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                ("mri_case", models.OneToOneField(blank=True, null=True, on_delete=django.db.models.deletion.CASCADE, related_name="inference_job", to="core.mricase")),
            ],
            options={"ordering": ["created_at"]},
        ),
        migrations.AddIndex(
            model_name="inferencejob",
            index=models.Index(fields=["status", "available_at"], name="core_infere_status_cc8fa7_idx"),
        ),
        migrations.AlterModelOptions(
            name="voicescreening",
            options={"ordering": ["-created_at", "-pk"]},
        ),
    ]
