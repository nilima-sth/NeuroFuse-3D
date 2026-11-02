from pathlib import Path

# Resolve data and artifact paths from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ARTIFACTS = {
    "voice_ensemble": REPO_ROOT / "ml/voice/artifacts/voice_ensemble/metadata.json",
}

DATA_DIR = REPO_ROOT / "data"
ACOUSTIC_DATA_DIR = DATA_DIR / "acoustic"
LINGUISTIC_DATA_DIR = DATA_DIR / "linguistic"
TRANSCRIPT_CSV = LINGUISTIC_DATA_DIR / "transcripts.csv"

NOTEBOOKS = {
    "voice_training": REPO_ROOT / "notebooks" / "voice_pytorch_training.ipynb",
}
