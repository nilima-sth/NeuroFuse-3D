"""Upload validation performed before clinical files reach ML parsers."""

import gzip
import struct

from django import forms
from django.conf import settings


def _read_nifti_header(upload):
    position = upload.tell()
    try:
        if upload.name.lower().endswith(".nii.gz"):
            with gzip.GzipFile(fileobj=upload, mode="rb") as stream:
                return stream.read(352)
        return upload.read(352)
    except (OSError, EOFError) as exc:
        raise forms.ValidationError("The compressed MRI file is not a readable NIfTI file.") from exc
    finally:
        upload.seek(position)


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

    header = _read_nifti_header(upload)

    if len(header) < 348:
        raise forms.ValidationError("The MRI file is too short to contain a NIfTI header.")
    header_size_le = struct.unpack("<I", header[:4])[0]
    header_size_be = struct.unpack(">I", header[:4])[0]
    if 348 not in {header_size_le, header_size_be}:
        raise forms.ValidationError("The MRI file does not contain a valid NIfTI-1 header.")
    return upload


def validate_research_mri_shape(upload):
    """Reject uploads that cannot satisfy the frozen R4 tensor contract."""
    if nifti_spatial_shape(upload) != (128, 128, 128):
        raise forms.ValidationError(
            "The research pipeline requires an already-preprocessed 3D 128³ NIfTI scan."
        )
    return upload


def nifti_spatial_shape(upload):
    """Read the three spatial dimensions without loading the image payload."""
    header = _read_nifti_header(upload)
    if len(header) < 56:
        raise forms.ValidationError("The MRI file is too short to contain NIfTI dimensions.")
    header_size_le = struct.unpack("<I", header[:4])[0]
    endian = "<" if header_size_le == 348 else ">"
    dimensions = struct.unpack(f"{endian}8h", header[40:56])
    if dimensions[0] < 3:
        return ()
    return tuple(dimensions[1:4])
