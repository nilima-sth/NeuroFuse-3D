"""Stable user-facing errors with correlatable private logs."""

import uuid


def error_reference(request):
    return getattr(request, "request_id", None) or uuid.uuid4().hex


def record_processing_error(logger, request, event, exc):
    reference = error_reference(request)
    logger.exception(
        "%s reference=%s exception_type=%s",
        event,
        reference,
        type(exc).__name__,
        extra={"request_id": reference},
    )
    return reference
