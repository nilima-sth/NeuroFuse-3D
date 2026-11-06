from django.db import migrations, models


OLD_VALUE = "moderate_severe"
NEW_VALUE = "dementia"
OLD_PROBABILITY_LABEL = "Moderate_Severe"
NEW_PROBABILITY_LABEL = "Dementia"


def use_corrected_label(apps, schema_editor):
    Patient = apps.get_model("core", "Patient")
    MRICase = apps.get_model("core", "MRICase")

    Patient.objects.filter(stage=OLD_VALUE).update(stage=NEW_VALUE)
    MRICase.objects.filter(assessment_level=OLD_VALUE).update(assessment_level=NEW_VALUE)

    for case in MRICase.objects.exclude(probabilities={}).iterator():
        probabilities = dict(case.probabilities or {})
        if OLD_PROBABILITY_LABEL not in probabilities:
            continue
        probabilities[NEW_PROBABILITY_LABEL] = probabilities.pop(OLD_PROBABILITY_LABEL)
        case.probabilities = probabilities
        case.save(update_fields=["probabilities"])


def restore_legacy_label(apps, schema_editor):
    Patient = apps.get_model("core", "Patient")
    MRICase = apps.get_model("core", "MRICase")

    Patient.objects.filter(stage=NEW_VALUE).update(stage=OLD_VALUE)
    MRICase.objects.filter(assessment_level=NEW_VALUE).update(assessment_level=OLD_VALUE)

    for case in MRICase.objects.exclude(probabilities={}).iterator():
        probabilities = dict(case.probabilities or {})
        if NEW_PROBABILITY_LABEL not in probabilities:
            continue
        probabilities[OLD_PROBABILITY_LABEL] = probabilities.pop(NEW_PROBABILITY_LABEL)
        case.probabilities = probabilities
        case.save(update_fields=["probabilities"])


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0018_modelrun_patient_review"),
    ]

    operations = [
        migrations.RunPython(use_corrected_label, restore_legacy_label),
        migrations.AlterField(
            model_name="mricase",
            name="assessment_level",
            field=models.CharField(
                blank=True,
                choices=[
                    ("non_demented", "Non-Demented"),
                    ("early_impairment", "Early Impairment"),
                    ("dementia", "Dementia (CDR ≥ 1)"),
                ],
                max_length=20,
            ),
        ),
        migrations.AlterField(
            model_name="patient",
            name="stage",
            field=models.CharField(
                choices=[
                    ("pending", "Awaiting assessment"),
                    ("non_demented", "Non-Demented"),
                    ("early_impairment", "Early Impairment"),
                    ("dementia", "Dementia (CDR ≥ 1)"),
                ],
                default="pending",
                max_length=20,
            ),
        ),
    ]
