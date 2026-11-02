"""Select a settings profile with ``NEUROFUSE_ENV``.

Local development is the only implicit profile. Deployments must set
``NEUROFUSE_ENV=production`` and satisfy that profile's required variables.
"""

import os

_environment = os.environ.get("NEUROFUSE_ENV", "local").strip().lower()

if _environment == "production":
    from .production import *  # noqa: F403
elif _environment == "test":
    from .test import *  # noqa: F403
elif _environment == "local":
    from .local import *  # noqa: F403
else:
    raise RuntimeError(
        "NEUROFUSE_ENV must be one of: local, test, production."
    )
