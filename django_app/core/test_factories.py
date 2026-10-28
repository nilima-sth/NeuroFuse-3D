from django.contrib.auth import get_user_model

from .models import Patient, UserProfile

User = get_user_model()


def make_user(email, password="NeuroPass!2026x"):
    return User.objects.create_user(username=email, email=email, password=password)


def make_doctor(email, password="NeuroPass!2026x", approved=True):
    user = make_user(email, password)
    user.profile.role = UserProfile.Role.DOCTOR
    user.profile.approved = approved
    user.profile.save(update_fields=["role", "approved"])
    return user


def make_patient(doctor, name="Test Patient", **kwargs):
    return Patient.objects.create(doctor=doctor, full_name=name, **kwargs)
