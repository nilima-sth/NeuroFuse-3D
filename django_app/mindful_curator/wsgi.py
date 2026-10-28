"""
WSGI config for mindful_curator project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.0/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

from mindful_curator.bootstrap import add_repository_root

add_repository_root()
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'mindful_curator.settings')

application = get_wsgi_application()
