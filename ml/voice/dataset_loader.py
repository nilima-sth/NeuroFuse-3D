import os
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

# Safely import the pathlib configurations we just created
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from configs.ml_paths import TRANSCRIPT_CSV, ACOUSTIC_DATA_DIR

class AlzheimerMultimodalDataset(Dataset):
    def __init__(self, transcript_csv=TRANSCRIPT_CSV, acoustic_dir=ACOUSTIC_DATA_DIR):
        """
        Loads the multimodal ADReSS challenge features using pathlib configurations.
        """
        # We wrap in str() just in case pandas expects a string instead of a PosixPath
        self.data = pd.read_csv(str(transcript_csv))
        self.acoustic_dir = acoustic_dir

        # Ensure target labels are binary for this phase: 0 (Control) and 1 (Alzheimer's)
        if 'diagnosis' in self.data.columns:
            self.data['label'] = self.data['diagnosis'].map({'Control': 0, 'Dementia': 1})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 1. Linguistic Output (Target ID and Text Data)
        patient_id = self.data.iloc[idx]['patient_id']
        transcript = self.data.iloc[idx]['transcript']
        label = self.data.iloc[idx]['label']

        # 2. Acoustic Output (Load pre-extracted Log-Mel Spectrogram .npy file)
        acoustic_file = self.acoustic_dir / f"{patient_id}_spectrogram.npy"

        # Check if file exists to prevent crashes during batching
        if not acoustic_file.exists():
            raise FileNotFoundError(f"Missing acoustic feature array for patient {patient_id} at {acoustic_file}")

        acoustic_features = np.load(str(acoustic_file))

        # Convert to PyTorch Tensors
        acoustic_tensor = torch.tensor(acoustic_features, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return acoustic_tensor, transcript, label_tensor

if __name__ == "__main__":
    print("DataLoader successfully mapped to your workspace paths!")
