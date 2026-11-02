from django.contrib.auth import get_user_model
from django.contrib.auth.backends import ModelBackend


class EmailBackend(ModelBackend):
    """Authenticate with an email address instead of a username.

    The stock ``User.email`` column has no unique constraint, so a duplicate is
    theoretically possible even though the signup form rejects them. If more
    than one account shares an address we refuse to guess and fail the login
    rather than silently signing someone into the wrong account.
    """

    def authenticate(self, request, username=None, password=None, **kwargs):
        User = get_user_model()
        identifier = username or kwargs.get(User.USERNAME_FIELD) or kwargs.get("email")
        if not identifier or password is None:
            return None

        matches = list(User.objects.filter(email__iexact=identifier)[:2])
        if len(matches) > 1:
            return None
        if matches:
            user = matches[0]
        else:
            # Fall back to username so /admin/ superuser logins keep working.
            try:
                user = User.objects.get(**{f"{User.USERNAME_FIELD}__iexact": identifier})
            except (User.DoesNotExist, User.MultipleObjectsReturned):
                # Equalise timing against the found-user path to avoid leaking
                # which addresses are registered.
                User().set_password(password)
                return None

        if user.check_password(password) and self.user_can_authenticate(user):
            return user
        return None
