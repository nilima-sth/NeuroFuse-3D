"""Compatibility shim: the shared MRI/clinical constants now live in ``ml.mri.shared``.

``src/mri/binary/protocol.py`` is hash-locked by the finished binary training workspace and
still imports ``PREPROCESSING_FINGERPRINT`` from here, so this module must keep exporting it.
"""

from ml.mri.shared import CLINICAL_COLUMN_MAP, PREPROCESSING_FINGERPRINT

__all__ = ["CLINICAL_COLUMN_MAP", "PREPROCESSING_FINGERPRINT"]
