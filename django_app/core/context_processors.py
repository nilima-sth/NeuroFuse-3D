from __future__ import annotations


def navigation(request):
    nav_items = [
        {"label": "Appointments", "url_name": "appointments"},
        {"label": "Wellness", "url_name": "wellness"},
        {"label": "MRI Analysis", "url_name": "mri_analysis"},
    ]
    current_page = getattr(getattr(request, "resolver_match", None), "url_name", "")
    return {"nav_items": nav_items, "current_page": current_page}
