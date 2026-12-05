#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""

import os
import sys
from pathlib import Path


def main() -> None:
    """Run administrative tasks."""
    webapp_dir = Path(__file__).resolve().parent
    repo_root = webapp_dir.parent
    ml_model_dir = repo_root / "ml-model"

    for path_entry in (str(webapp_dir), str(ml_model_dir)):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "gastro_ai.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
