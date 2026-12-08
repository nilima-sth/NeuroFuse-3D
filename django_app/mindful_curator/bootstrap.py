"""Make sibling ML/config packages importable for source-tree commands.

Installed deployments receive these packages from ``pyproject.toml``. This
resolved path only supports direct `manage.py`/WSGI execution from a checkout;
it never depends on the process working directory.
"""

import sys
from pathlib import Path


def add_repository_root():
    repository_root = Path(__file__).resolve().parents[2]
    root_text = str(repository_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    src_text = str(repository_root / "src")
    if src_text not in sys.path:
        sys.path.insert(0, src_text)
