"""Import ADReSS-IS2020 speech samples as idempotent, research-only demo
patients, each paired with its own WAV recording and transcript.

ADReSS is a separate research subject pool from OASIS: these patients are
never attached to an OASIS/MRI record. Age, sex, and (for the labelled
train/cc and train/cd splits) MMSE are parsed straight from the CHAT
``@ID:`` header line that DementiaBank ships with every transcript, e.g.::

    @ID: eng|Pitt|PAR|71;|male|Control||Participant|28||

Field order for the PAR (participant) line is language|corpus|code|age;|sex|
group|SES|role|MMSE|... -- verified empirically across every train transcript
(11 pipe-separated fields, 9th field numeric in the 0-30 MMSE range). The
blind test split withholds group and MMSE (``_X_`` / empty), which this
importer preserves as missing rather than guessing a value.
"""

import re
from datetime import date
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from core.models import ClinicalFeatureSnapshot, Patient

GROUP_STAGE = {
    "cc": Patient.Stage.NON_DEMENTED,
    "cd": Patient.Stage.EARLY_IMPAIRMENT,
}
GROUP_LABEL = {
    "test": "Unlabeled (blind test split)",
    "cc": "Control",
    "cd": "ProbableAD",
}
_TIMING_CODE = re.compile(r"\x15?\d+_\d+\x15?")
_CHAT_SYMBOLS = re.compile(r"[‘’]|\[.*?\]")


def parse_cha_header(text):
    """Return {"age", "sex", "mmse", "group"} parsed from the @ID:...|PAR|... line."""
    for line in text.splitlines():
        if not line.startswith("@ID:") or "|PAR|" not in line:
            continue
        fields = line.split("\t", 1)[-1].strip().split("|")
        if len(fields) < 9:
            return {}
        result = {}
        try:
            result["age"] = float(fields[3].rstrip(";"))
        except ValueError:
            pass
        sex_raw = fields[4].strip().lower()
        if sex_raw == "male":
            result["sex"] = Patient.Sex.MALE
        elif sex_raw == "female":
            result["sex"] = Patient.Sex.FEMALE
        group_raw = fields[5].strip()
        if group_raw and not group_raw.startswith("_"):
            result["group"] = group_raw
        try:
            result["mmse"] = float(fields[8].strip())
        except ValueError:
            pass
        return result
    return {}


def extract_par_transcript(text):
    """Join the participant's (*PAR:) spoken lines into one plain-text transcript."""
    utterances = []
    in_par = False
    for line in text.splitlines():
        if line.startswith("*PAR:"):
            in_par = True
            utterances.append(line[len("*PAR:"):].strip())
        elif line.startswith(("*", "%", "@")):
            in_par = False
        elif in_par and line.startswith("\t"):
            utterances[-1] += " " + line.strip()
    cleaned = []
    for utterance in utterances:
        utterance = _TIMING_CODE.sub("", utterance)
        utterance = _CHAT_SYMBOLS.sub("", utterance)
        utterance = re.sub(r"\s+", " ", utterance).strip()
        if utterance:
            cleaned.append(utterance)
    return " ".join(cleaned)


class Command(BaseCommand):
    help = "Import ADReSS-IS2020 speech samples as idempotent demo patients paired with a WAV + transcript."

    def add_arguments(self, parser):
        parser.add_argument(
            "--data-root", type=Path, default=None,
            help="Path to the extracted ADReSS-IS2020-data folder (defaults to <repo>/ADReSS-IS2020-data/ADReSS-IS2020-data).",
        )
        parser.add_argument("--doctor", required=True, help="Clinician username to own imported demo records.")
        parser.add_argument("--purge", action="store_true", help="Remove only this clinician's ADReSS demo records, then exit.")

    @transaction.atomic
    def handle(self, *args, **options):
        user = get_user_model().objects.filter(username=options["doctor"]).first()
        if not user:
            raise CommandError("The --doctor user does not exist.")
        if options["purge"]:
            deleted, _ = Patient.objects.filter(doctor=user, is_demo=True, source_dataset="ADReSS").delete()
            self.stdout.write(self.style.SUCCESS(f"Removed {deleted} ADReSS demo records."))
            return

        data_root = options["data_root"] or (settings.REPO_ROOT / "ADReSS-IS2020-data" / "ADReSS-IS2020-data")
        if not data_root.is_dir():
            raise CommandError(f"ADReSS data folder not found: {data_root}. See demo_test_data/README.md.")

        splits = [
            ("test", data_root / "test" / "transcription", data_root / "test" / "Full_wave_enhanced_audio"),
            ("cc", data_root / "train" / "transcription" / "cc", data_root / "train" / "Full_wave_enhanced_audio" / "cc"),
            ("cd", data_root / "train" / "transcription" / "cd", data_root / "train" / "Full_wave_enhanced_audio" / "cd"),
        ]
        imported = snapshots = paired = 0
        for split, transcript_dir, audio_dir in splits:
            if not transcript_dir.is_dir() or not audio_dir.is_dir():
                continue
            for cha_path in sorted(transcript_dir.glob("*.cha")):
                subject_id = cha_path.stem
                wav_path = audio_dir / f"{subject_id}.wav"
                if not wav_path.is_file():
                    continue
                raw_text = cha_path.read_text(encoding="utf-8", errors="ignore")
                header = parse_cha_header(raw_text)
                transcript_text = extract_par_transcript(raw_text)
                stage = GROUP_STAGE.get(split, Patient.Stage.PENDING)

                patient, created = Patient.objects.update_or_create(
                    doctor=user, source_dataset="ADReSS", external_subject_id=subject_id,
                    defaults={
                        "full_name": f"ADReSS {subject_id}", "is_demo": True,
                        "sex": header.get("sex", Patient.Sex.UNKNOWN), "stage": stage,
                    },
                )
                imported += int(created)

                values = {}
                if "age" in header:
                    values["age_at_visit"] = header["age"]
                if "sex" in header:
                    values["sex"] = header["sex"]
                if "mmse" in header:
                    values["MMSE"] = header["mmse"]

                research = {
                    "demo_voice_wav": str(wav_path.resolve()),
                    "demo_voice_transcript_path": str(cha_path.resolve()),
                    "demo_voice_transcript_text": transcript_text,
                    "demo_voice_group": GROUP_LABEL.get(split, header.get("group", split)),
                    "demo_voice_split": split,
                }
                _, made = ClinicalFeatureSnapshot.objects.update_or_create(
                    patient=patient, source="dataset_import", source_dataset="ADReSS", external_subject_id=subject_id,
                    defaults={
                        "recorded_date": date.today(), "created_by": user,
                        "values": values, "research_metadata": research, "raw_source_payload": header,
                    },
                )
                snapshots += int(made)
                paired += 1

        self.stdout.write(self.style.SUCCESS(
            f"ADReSS import complete: patients created {imported}; snapshots created {snapshots}; "
            f"paired wav+transcript {paired}."
        ))
