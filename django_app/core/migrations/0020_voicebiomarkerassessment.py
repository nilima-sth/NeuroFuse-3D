from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0019_correct_cdr_dementia_label"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name="VoiceBiomarkerAssessment",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("task_reference", models.CharField(max_length=80)),
                ("language", models.CharField(choices=[("en", "English"), ("ne", "Nepali")], max_length=10)),
                ("method_version", models.CharField(default="energy-descriptive-v1", max_length=30)),
                ("measurements", models.JSONField(default=dict)),
                ("quality_flags", models.JSONField(default=list)),
                ("comparison_conditions_confirmed", models.BooleanField(default=False)),
                ("created_by", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT,
                                                related_name="voice_biomarker_assessments", to=settings.AUTH_USER_MODEL)),
                ("patient", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT,
                                             related_name="voice_biomarker_assessments", to="core.patient")),
            ],
            options={"ordering": ["-created_at", "-pk"]},
        ),
    ]
