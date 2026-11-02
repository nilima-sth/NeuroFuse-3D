"""Turn the hardcoded AVAILABLE_DOCTORS list into real rows.

The list previously lived in ``core/views.py`` as four dicts. Each becomes a
``User`` with the doctor role plus a ``DoctorProfile``, so appointments can
point at a clinician rather than storing their name as text.

The accounts are created with an **unusable password** - nobody can sign in as
them until an administrator sets one in ``/admin/``. That is deliberate: a
seeded account with a known password would be a back door.
"""

from django.db import migrations


SEED_DOCTORS = [
    {
        "username": "dr.sharma",
        "email": "dr.sharma@neurofuse.local",
        "display_name": "Dr Sharma",
        "specialty": "Memory and cognition",
        "photo": "core/images/doctors/dr-sharma.svg",
        "weekdays": [0, 1, 2, 3],
        "windows": ["morning", "afternoon"],
    },
    {
        "username": "dr.patel",
        "email": "dr.patel@neurofuse.local",
        "display_name": "Dr Patel",
        "specialty": "Neurology review",
        "photo": "core/images/doctors/dr-patel.svg",
        "weekdays": [1, 2, 4],
        "windows": ["afternoon", "evening"],
    },
    {
        "username": "dr.lopez",
        "email": "dr.lopez@neurofuse.local",
        "display_name": "Dr Lopez",
        "specialty": "Imaging follow-up",
        "photo": "core/images/doctors/dr-lopez.svg",
        "weekdays": [0, 3, 4],
        "windows": ["morning", "evening"],
    },
    {
        "username": "dr.chen",
        "email": "dr.chen@neurofuse.local",
        "display_name": "Dr Chen",
        "specialty": "Care planning",
        "photo": "core/images/doctors/dr-chen.svg",
        "weekdays": [2, 3, 5],
        "windows": ["morning", "afternoon"],
    },
]


def seed(apps, schema_editor):
    User = apps.get_model("auth", "User")
    UserProfile = apps.get_model("core", "UserProfile")
    DoctorProfile = apps.get_model("core", "DoctorProfile")

    for entry in SEED_DOCTORS:
        user, created = User.objects.get_or_create(
            username=entry["username"],
            defaults={
                "email": entry["email"],
                "first_name": "",
                "last_name": entry["display_name"],
                "is_active": True,
            },
        )
        if created:
            # Historical models have no set_unusable_password(); the "!" prefix
            # is exactly what Django writes for an unusable password.
            user.password = "!"
            user.save(update_fields=["password"])

        UserProfile.objects.update_or_create(
            user=user, defaults={"role": "doctor", "full_name": entry["display_name"]},
        )
        DoctorProfile.objects.update_or_create(
            user=user,
            defaults={
                "display_name": entry["display_name"],
                "specialty": entry["specialty"],
                "photo": entry["photo"],
                "weekdays": entry["weekdays"],
                "windows": entry["windows"],
                "accepting_patients": True,
            },
        )


def unseed(apps, schema_editor):
    User = apps.get_model("auth", "User")
    User.objects.filter(username__in=[e["username"] for e in SEED_DOCTORS]).delete()


class Migration(migrations.Migration):

    dependencies = [("core", "0007_doctor_directory")]

    operations = [migrations.RunPython(seed, unseed)]
