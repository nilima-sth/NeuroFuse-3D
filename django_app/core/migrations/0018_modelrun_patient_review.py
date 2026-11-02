from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
        ("core", "0017_alter_chatmessage_category"),
    ]

    operations = [
        migrations.AddField(
            model_name="modelrun",
            name="patient_review_note",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="modelrun",
            name="patient_review_status",
            field=models.CharField(
                choices=[
                    ("pending", "Awaiting clinician review"),
                    ("released", "Released to patient"),
                    ("withheld", "Withheld from patient"),
                ],
                default="pending",
                max_length=20,
            ),
        ),
        migrations.AddField(
            model_name="modelrun",
            name="patient_reviewed_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="modelrun",
            name="patient_reviewed_by",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.PROTECT,
                related_name="patient_reviewed_model_runs",
                to=settings.AUTH_USER_MODEL,
            ),
        ),
        migrations.AddIndex(
            model_name="modelrun",
            index=models.Index(
                fields=["patient_review_status", "-created_at"],
                name="core_modelr_patient_c829cc_idx",
            ),
        ),
    ]
