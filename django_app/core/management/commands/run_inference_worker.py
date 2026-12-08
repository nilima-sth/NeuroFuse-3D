import time

from django.conf import settings
from django.core.management.base import BaseCommand

from core.services.jobs import claim_next_job, process_job, recover_stale_jobs


class Command(BaseCommand):
    help = "Run the durable NeuroFuse inference worker."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="Process at most one job and exit.")
        parser.add_argument("--poll-seconds", type=float, default=settings.INFERENCE_JOB_POLL_SECONDS)

    def handle(self, *args, **options):
        import torch

        # CPU inference on large 3D volumes otherwise oversubscribes laptop cores.
        torch.set_num_threads(2)
        recover_stale_jobs()
        while True:
            job = claim_next_job()
            if job:
                self.stdout.write(f"Processing inference job {job.pk}")
                process_job(job.pk)
            elif options["once"]:
                return
            else:
                time.sleep(max(options["poll_seconds"], 0.25))
            if options["once"]:
                return
