"""One-command, idempotent setup for the NeuroFuse research demo."""

from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management import BaseCommand, CommandError, call_command


class Command(BaseCommand):
    help = "Import the supplied OASIS-aligned demo data without touching non-demo records."

    def add_arguments(self, parser):
        parser.add_argument("--csv", type=Path, default=None, help="Path to aligned_clinical_features.csv")
        parser.add_argument("--doctor", default=None, help="Existing clinician username (defaults to the first doctor).")

    def handle(self, *args, **options):
        csv_path = options["csv"] or settings.BASE_DIR.parent / "aligned_clinical_features.csv"
        if not csv_path.is_file():
            raise CommandError(f"CSV not found: {csv_path}. See docs/DEMO_SETUP.md.")
        User = get_user_model()
        doctor = options["doctor"]
        if doctor is None:
            doctor = User.objects.filter(profile__role="doctor", profile__approved=True).order_by("username").values_list("username", flat=True).first()
        if not doctor:
            raise CommandError("Create or select an approved doctor with --doctor before setup.")
        self.stdout.write(f"Importing OASIS demo data from {csv_path}")
        call_command("import_oasis_demo", str(csv_path), doctor=doctor)
        self.stdout.write(self.style.SUCCESS("NeuroFuse demo setup complete. No non-demo records were deleted."))
