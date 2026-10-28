"""Upload validation performed before clinical files reach ML parsers."""

import gzip
import struct

from django import forms
from django.conf import settings


def validate_voice_upload(upload):
    if not upload or upload.size <= 0:
        raise forms.ValidationError("Upload a non-empty voice recording.")
    if upload.size > settings.VOICE_MAX_UPLOAD_BYTES:
        raise forms.ValidationError("Voice recordings must be 30 MB or smaller.")
    return upload


def validate_mri_upload(upload):
    if not upload or upload.size <= 0:
        raise forms.ValidationError("Upload a non-empty NIfTI MRI file.")
    if upload.size > settings.MRI_MAX_UPLOAD_BYTES:
        raise forms.ValidationError("MRI files must be 512 MB or smaller.")

    name = upload.name.lower()
    if not (name.endswith(".nii") or name.endswith(".nii.gz")):
        raise forms.ValidationError("Upload a .nii or .nii.gz MRI file.")

    position = upload.tell()
    try:
        if name.endswith(".nii.gz"):
            with gzip.GzipFile(fileobj=upload, mode="rb") as stream:
                header = stream.read(352)
        else:
            header = upload.read(352)
    except (OSError, EOFError) as exc:
        raise forms.ValidationError("The compressed MRI file is not a readable NIfTI file.") from exc
    finally:
        upload.seek(position)

    if len(header) < 348:
        raise forms.ValidationError("The MRI file is too short to contain a NIfTI header.")
    header_size_le = struct.unpack("<I", header[:4])[0]
    header_size_be = struct.unpack(">I", header[:4])[0]
    if 348 not in {header_size_le, header_size_be}:
        raise forms.ValidationError("The MRI file does not contain a valid NIfTI-1 header.")
    return upload
