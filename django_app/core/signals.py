from django.conf import settings
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import UserProfile


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def ensure_user_profile(sender, instance, created, **kwargs):
    """Guarantee every User has a profile.

    The signup form creates its own profile explicitly, so this mainly covers
    users made outside it - `createsuperuser`, the admin, shell scripts and
    tests. Staff/superusers default to the doctor role since they need clinical
    access; everyone else defaults to patient.
    """
    if not created:
        return
    if UserProfile.objects.filter(user=instance).exists():
        return

    role = (
        UserProfile.Role.DOCTOR
        if (instance.is_superuser or instance.is_staff)
        else UserProfile.Role.PATIENT
    )
    UserProfile.objects.create(
        user=instance,
        role=role,
        full_name=instance.get_full_name() or "",
    )
