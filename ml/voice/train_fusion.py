import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from configs.ml_paths import ACOUSTIC_DATA_DIR, TRANSCRIPT_CSV

from models import AcousticCNN, LinguisticTransformer

MODEL_SAVE_PATH = Path(__file__).resolve().parent / "xgb_fusion_model.json"
LABEL_MAP = {"Control": 0, "Dementia": 1}
RANDOM_STATE = 42


def extract_fused_features(df, device):
    acoustic_model = AcousticCNN(embedding_dim=512).to(device).eval()
    linguistic_model = LinguisticTransformer(
        model_name="distilbert-base-uncased", embedding_dim=768
    ).to(device).eval()

    fused_features, labels, splits, skipped = [], [], [], []

    print("\n--- EXTRACTING MULTIMODAL FEATURES ---")
    with torch.no_grad():
        for _, row in df.iterrows():
            pid = row["patient_id"]
            spec_path = ACOUSTIC_DATA_DIR / f"{pid}_spectrogram.npy"
            if not spec_path.exists():
                skipped.append(pid)
                continue

            spec_arr = np.load(str(spec_path))
            spec_tensor = (
                torch.tensor(spec_arr, dtype=torch.float32)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device)
            )
            ac_vector = acoustic_model(spec_tensor).cpu().numpy().squeeze(0)

            text = str(row["transcript"]).strip() if pd.notna(row["transcript"]) else ""
            ling_vector = (
                linguistic_model([text], device=device).cpu().numpy().squeeze(0)
            )

            fused_features.append(np.concatenate([ac_vector, ling_vector]))
            labels.append(row["label"])
            splits.append(row["split"])

    if skipped:
        print(f"Skipped {len(skipped)} patients with no spectrogram file: {skipped}")

    return np.array(fused_features), np.array(labels), np.array(splits)


def load_labeled_data():
    if not TRANSCRIPT_CSV.exists():
        raise FileNotFoundError(f"Transcript CSV not found at {TRANSCRIPT_CSV}")

    df = pd.read_csv(str(TRANSCRIPT_CSV))
    df = df[df["diagnosis"].isin(LABEL_MAP)].copy()
    df["label"] = df["diagnosis"].map(LABEL_MAP)

    if df.empty:
        raise ValueError(
            f"No rows with a Control/Dementia label found in {TRANSCRIPT_CSV}"
        )

    return df


def split_features(X, y, splits):
    # The ADReSS "test" split in this CSV carries no ground-truth diagnosis
    # (all rows are "Unknown" and get filtered out above), so a real held-out
    # test partition only exists if both labeled splits are non-empty.
    has_both_splits = "train" in splits and "test" in splits
    if has_both_splits:
        train_idx = np.where(splits == "train")[0]
        test_idx = np.where(splits == "test")[0]
        if len(train_idx) and len(test_idx):
            return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    print("No labeled test split available — using a stratified 80/20 split of the labeled data instead.")
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def main():
    df = load_labeled_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting features using device: {device}")

    X, y, splits = extract_fused_features(df, device)
    print(f"\nMultimodal feature matrix built. Shape: {X.shape}")

    X_train, X_test, y_train, y_test = split_features(X, y, splits)
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    print("\n--- TRAINING XGBOOST FUSION CLASSIFIER ---")
    xgb = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    xgb.fit(X_train, y_train)

    y_pred = xgb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n================ EVALUATION RESULTS ================")
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Control", "Dementia"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("====================================================")

    xgb.save_model(str(MODEL_SAVE_PATH))
    print(f"\nTrained XGBoost model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
