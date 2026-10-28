import base64
import io
from pathlib import Path
from time import time

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SITE_PACKAGES = REPO_ROOT / "venv" / "lib" / "python3.12" / "site-packages"

def predict_voice(raw_bytes, metadata):
    """Load the voice ML stack only when a voice screening is requested."""
    from ml.voice.pipeline import predict_voice as run_voice_prediction

    return run_voice_prediction(raw_bytes, metadata)

def next_patient_id():
    return int(time())

def pil_image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
