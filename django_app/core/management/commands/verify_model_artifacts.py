from django.core.management.base import BaseCommand, CommandError

from ml.artifacts import ArtifactIntegrityError, verify_manifest_artifacts


class Command(BaseCommand):
    help = "Verify every serialized model artifact against configs/model_manifest.json."

    def handle(self, *args, **options):
        try:
            verified = verify_manifest_artifacts()
        except ArtifactIntegrityError as exc:
            raise CommandError(str(exc)) from exc
        for artifact in verified:
            self.stdout.write(f"verified {artifact}")
        self.stdout.write(self.style.SUCCESS(f"Verified {len(verified)} model artifacts."))
