import base64
import io
from pathlib import Path
from time import time

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SITE_PACKAGES = REPO_ROOT / "venv" / "lib" / "python3.12" / "site-packages"

def next_patient_id():
    return int(time())

def pil_image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
