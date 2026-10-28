"""Shared object-level access policies for clinical records and files."""

from django.db.models import Q

from core.models import MRICase, Patient, UserProfile


def is_approved_doctor(user):
    if not getattr(user, "is_authenticated", False):
        return False
    if user.is_superuser:
        return True
    profile = getattr(user, "profile", None)
    return bool(
        profile
        and profile.role == UserProfile.Role.DOCTOR
        and profile.approved
    )


def patients_for_doctor(user):
    if not is_approved_doctor(user):
        return Patient.objects.none()
    return Patient.objects.filter(doctor=user).select_related("user")


def accessible_mri_cases(user):
    if not getattr(user, "is_authenticated", False):
        return MRICase.objects.none()
    if user.is_superuser:
        return MRICase.objects.all()
    if is_approved_doctor(user):
        return MRICase.objects.filter(Q(user=user) | Q(patient__doctor=user)).distinct()
    return MRICase.objects.filter(Q(user=user) | Q(patient__user=user)).distinct()
