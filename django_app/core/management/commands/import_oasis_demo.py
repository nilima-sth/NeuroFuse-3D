"""Import aligned OASIS research rows as clearly marked demo records."""

import csv
from datetime import date
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from core.models import ClinicalFeatureSnapshot, Patient


CLINICAL_FIELDS = {
    "apoe", "age_at_visit", "education_years", "daddem", "momdem", "MMSE",
    "ANIMALS", "tma", "tmb", "srtfree", "srttotal", "VEG", "digsym",
    "asscmem", "mentcont", "DEP",
}
RESEARCH_FIELDS = {
    "CDRTOT", "CDRSUM", "memory", "orient", "judgment", "commun", "homehobb",
    "perscare", "scan_days_to_visit", "time_delta_days", "cognitive_time_delta_days",
    "diagnosis_time_delta_days", "target_class", "class_folder", "folder_class",
    "class_match", "meta_dx1", "filename",
}


def nullable_number(value):
    if value is None or str(value).strip() in {"", "nan", "NaN", "None"}:
        return None
    return float(value)


def oasis_sex(value):
    """OASIS-3 UDS GENDER is 1=Male, 2=Female (training preserves 1/2)."""
    code = nullable_number(value)
    return {1.0: Patient.Sex.MALE, 2.0: Patient.Sex.FEMALE}.get(code, Patient.Sex.UNKNOWN)


class Command(BaseCommand):
    help = "Import OASIS-aligned CSV rows as idempotent, research-only demo patients."

    def add_arguments(self, parser):
        parser.add_argument("csv_path", type=Path)
        parser.add_argument("--doctor", required=True, help="Clinician username to own imported demo records.")
        parser.add_argument("--purge", action="store_true", help="Remove only this clinician's OASIS demo records, then exit.")

    @transaction.atomic
    def handle(self, *args, **options):
        user = get_user_model().objects.filter(username=options["doctor"]).first()
        if not user:
            raise CommandError("The --doctor user does not exist.")
        if options["purge"]:
            deleted, _ = Patient.objects.filter(doctor=user, is_demo=True, source_dataset="OASIS").delete()
            self.stdout.write(self.style.SUCCESS(f"Removed {deleted} OASIS demo records."))
            return

        path = options["csv_path"]
        if not path.is_file():
            raise CommandError(f"CSV not found: {path}")
        fixture_root = path.parent / "data" / "data" / "preprocessed"
        imported = snapshots = matched = missing = incomplete = 0
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                subject_id = (row.get("OASISID") or "").strip()
                if not subject_id:
                    continue
                patient, created = Patient.objects.update_or_create(
                    doctor=user, source_dataset="OASIS", external_subject_id=subject_id,
                    defaults={
                        "full_name": f"OASIS {subject_id}", "is_demo": True,
                        "sex": oasis_sex(row.get("sex")), "stage": Patient.Stage.PENDING,
                    },
                )
                imported += int(created)
                values = {key: nullable_number(row.get(key)) for key in CLINICAL_FIELDS}
                values["sex"] = oasis_sex(row.get("sex"))
                values = {key: value for key, value in values.items() if value is not None and value != "unknown"}
                research = {key: row.get(key) for key in RESEARCH_FIELDS if row.get(key) not in (None, "")}
                filename = (row.get("filename") or "").strip()
                fixtures = list(fixture_root.rglob(filename)) if filename and fixture_root.exists() else []
                if fixtures:
                    research["demo_mri_fixture"] = str(fixtures[0])
                    matched += 1
                else:
                    missing += 1
                if len(values) < len(CLINICAL_FIELDS):
                    incomplete += 1
                _, made = ClinicalFeatureSnapshot.objects.update_or_create(
                    patient=patient, source="dataset_import", source_dataset="OASIS", external_subject_id=subject_id,
                    defaults={"recorded_date": date.today(), "created_by": user, "values": values,
                              "research_metadata": research, "raw_source_payload": row},
                )
                snapshots += int(made)
        self.stdout.write(self.style.SUCCESS(
            f"OASIS import complete: patients created {imported}; snapshots created {snapshots}; "
            f"MRI fixtures matched {matched}; missing {missing}; rows with incomplete clinical values {incomplete}."
        ))
