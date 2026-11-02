"""Seed a small, realistic-looking clinic cohort for product demos.

Selects rows from the aligned OASIS CSV that have a complete clinical
profile AND a matching preprocessed MRI fixture, then creates them as
ordinary clinic records (no demo flags/badges) under the given clinician,
with natural patient names. The original dataset reference is kept only in
the snapshot's internal research metadata so demo scan auto-matching still
works.
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from core.models import ClinicalFeatureSnapshot, Patient

CLINICAL_FIELDS = (
    "apoe", "age_at_visit", "education_years", "daddem", "momdem", "MMSE",
    "ANIMALS", "tma", "tmb", "srtfree", "srttotal", "VEG", "digsym",
    "asscmem", "mentcont", "DEP",
)
CLASS_TO_STAGE = {
    "Non_Demented": Patient.Stage.NON_DEMENTED,
    "Early_Impairment": Patient.Stage.EARLY_IMPAIRMENT,
    "Moderate_Severe": Patient.Stage.MODERATE_SEVERE,
}
NAME_POOL = [
    "Robert Ellison", "Margaret Hollis", "Samuel Whitfield", "Eleanor Vance",
    "Arthur Pemberton", "Dorothy Langford", "Winston Carrow", "Beatrice Alden",
    "Harold Grimshaw", "Vivian Ashcroft", "Reginald Fairbank", "Cecilia Thorne",
    "Edmund Halloway", "Prudence Weller", "Alfred Dunmore", "Rosalind Mercer",
    "Theodore Blackwell", "Henrietta Sinclair", "Clifford Marsh", "Agatha Rowley",
    "Nathaniel Crane", "Lydia Farrow", "Barnaby Cole", "Miriam Stiles",
    "Geoffrey Talbot", "Constance Reed", "Malcom Ferrier", "Iris Delgado",
    "Stanislav Petrov", "Yusuf Karim",
]


def nullable_number(value):
    if value is None or str(value).strip() in {"", "nan", "NaN", "None"}:
        return None
    return float(value)


def oasis_sex(value):
    code = nullable_number(value)
    return {1.0: Patient.Sex.MALE, 2.0: Patient.Sex.FEMALE}.get(code, Patient.Sex.UNKNOWN)


class Command(BaseCommand):
    help = (
        "Create a compact demo-ready cohort of ordinary clinic records "
        "(complete profiles, matched scans, real-style names) for one clinician."
    )

    def add_arguments(self, parser):
        parser.add_argument("--csv", type=Path, default=None)
        parser.add_argument("--doctor", required=True)
        parser.add_argument("--per-class", type=int, default=3)
        parser.add_argument("--seed", type=int, default=42)

    @transaction.atomic
    def handle(self, *args, **options):
        user = get_user_model().objects.filter(username=options["doctor"]).first()
        if not user:
            raise CommandError("The --doctor user does not exist.")

        csv_path = options["csv"] or Path(__file__).resolve().parents[4] / "aligned_clinical_features.csv"
        if not csv_path.is_file():
            raise CommandError(f"CSV not found: {csv_path}")
        fixture_root = csv_path.parent / "data" / "data" / "preprocessed"
        if not fixture_root.exists():
            raise CommandError(f"Fixture root not found: {fixture_root}")

        per_class = options["per_class"]
        rng = random.Random(options["seed"])

        buckets: dict[str, list[dict]] = {name: [] for name in CLASS_TO_STAGE}
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                target = (row.get("class_folder") or "").strip()
                if target not in buckets:
                    continue
                values = {key: nullable_number(row.get(key)) for key in CLINICAL_FIELDS}
                if any(value is None for value in values.values()):
                    continue  # incomplete profile -> skip
                filename = (row.get("filename") or "").strip()
                matches = list(fixture_root.rglob(filename)) if filename else []
                if not matches:
                    continue  # no scan -> skip
                buckets[target].append({"values": values, "fixture": str(matches[0]), "row": row})

        names = NAME_POOL[:]
        rng.shuffle(names)
        picked: list[tuple[str, dict]] = []
        for target, candidates in buckets.items():
            rng.shuffle(candidates)
            for entry in candidates[:per_class]:
                if not names:
                    break
                picked.append((names.pop(), entry | {"target_class": target}))

        today = timezone.localdate()
        created = 0
        for index, (name, entry) in enumerate(picked):
            row, values = entry["row"], entry["values"]
            age = int(values["age_at_visit"])
            last_visit = today - timedelta(days=6 + index * 3)
            patient, _ = Patient.objects.update_or_create(
                doctor=user, full_name=name,
                defaults={
                    "sex": oasis_sex(row.get("sex")),
                    "stage": CLASS_TO_STAGE[entry["target_class"]],
                    "date_of_birth": date(today.year - age, 3, 15),
                    "last_visit": last_visit,
                    "is_demo": False,
                    "source_dataset": "",
                    "external_subject_id": "",
                    "notes": "",
                },
            )
            snapshot_values = dict(values)
            snapshot_values["sex"] = oasis_sex(row.get("sex"))
            ClinicalFeatureSnapshot.objects.update_or_create(
                patient=patient, source="clinician", source_dataset="", external_subject_id="",
                defaults={
                    "evaluation_case": None,
                    "recorded_date": last_visit,
                    "created_by": user,
                    "values": snapshot_values,
                    "research_metadata": {
                        "demo_mri_fixture": entry["fixture"],
                        "cohort_reference": (row.get("OASISID") or "").strip(),
                    },
                    "raw_source_payload": {},
                },
            )
            created += 1

        summary = ", ".join(f"{k}: {len(v)} eligible" for k, v in buckets.items())
        self.stdout.write(self.style.SUCCESS(
            f"Clinic cohort ready for {user.username}: {created} patients "
            f"({per_class} per class). Eligibility pool -- {summary}."
        ))
