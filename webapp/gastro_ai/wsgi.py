"""WSGI config for Blockchain Gastro AI."""

import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "gastro_ai.settings")
application = get_wsgi_application()
