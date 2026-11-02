import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(str(Path(__file__).resolve().parents[2]))
from configs.ml_paths import ACOUSTIC_DATA_DIR, TRANSCRIPT_CSV

from models import AcousticCNN, LinguisticTransformer

MODEL_SAVE_PATH = Path(__file__).resolve().parent / "multimodal_finetuned.pt"
LABEL_MAP = {"Control": 0, "Dementia": 1}
RANDOM_STATE = 42
N_FOLDS = 5
N_EPOCHS = 25
PATIENCE = 6
LR = 1e-5
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1
FREQ_MASK_PARAM = 16
TIME_MASK_PARAM = 40


def load_usable_data():
    """Only the 40 patients that actually have a non-empty transcript are
    usable end-to-end: the linguistic branch has nothing to learn from on
    the other 68 rows, so mixing them in would just teach it to fit noise
    from an empty-string embedding."""
    if not TRANSCRIPT_CSV.exists():
        raise FileNotFoundError(f"Transcript CSV not found at {TRANSCRIPT_CSV}")

    df = pd.read_csv(str(TRANSCRIPT_CSV))
    df = df[df["diagnosis"].isin(LABEL_MAP)].copy()
    df["transcript"] = df["transcript"].fillna("")
    df = df[df["transcript"].str.strip() != ""].copy()
    df["label"] = df["diagnosis"].map(LABEL_MAP)

    df = df[df["patient_id"].apply(
        lambda pid: (ACOUSTIC_DATA_DIR / f"{pid}_spectrogram.npy").exists()
    )].reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable patients with both transcript and spectrogram found.")

    return df


def spec_augment(spec, freq_mask_param=FREQ_MASK_PARAM, time_mask_param=TIME_MASK_PARAM):
    """SpecAugment-style masking. Cheap regularizer that helps a lot when
    a CNN this size is fine-tuned on only ~32 spectrograms per fold."""
    spec = spec.clone()
    n_mels, n_steps = spec.shape

    f = np.random.randint(0, freq_mask_param)
    f0 = np.random.randint(0, max(1, n_mels - f))
    spec[f0:f0 + f, :] = spec.mean()

    t = np.random.randint(0, min(time_mask_param, n_steps))
    t0 = np.random.randint(0, max(1, n_steps - t))
    spec[:, t0:t0 + t] = spec.mean()

    return spec


class PatientDataset(torch.utils.data.Dataset):
    def __init__(self, df, acoustic_dir, augment=False):
        self.df = df.reset_index(drop=True)
        self.acoustic_dir = acoustic_dir
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        spec = np.load(str(self.acoustic_dir / f"{row['patient_id']}_spectrogram.npy"))
        spec_tensor = torch.tensor(spec, dtype=torch.float32)
        if self.augment:
            spec_tensor = spec_augment(spec_tensor)
        return spec_tensor.unsqueeze(0), str(row["transcript"]), int(row["label"])


def collate_fn(batch):
    specs, texts, labels = zip(*batch)
    # Spectrograms have variable time-length; pad to the batch max instead
    # of resizing, so the CNN never sees interpolated/distorted frames.
    max_len = max(s.shape[-1] for s in specs)
    padded = torch.zeros(len(specs), 1, specs[0].shape[1], max_len)
    for i, s in enumerate(specs):
        padded[i, :, :, :s.shape[-1]] = s
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    return padded, list(texts), labels_tensor


class MultimodalClassifier(nn.Module):
    """Joint acoustic + linguistic classifier with most of both backbones
    frozen. At n=40 samples, unfreezing everything (as in a naive
    end-to-end fine-tune) overfits within a couple of epochs; only the
    last block of each backbone plus the fusion head are trainable."""

    def __init__(self, acoustic_dim=512, linguistic_dim=768, hidden_dim=256, dropout=0.5):
        super().__init__()
        self.acoustic = AcousticCNN(embedding_dim=acoustic_dim)
        self.linguistic = LinguisticTransformer(embedding_dim=linguistic_dim)
        self._freeze_backbones()

        self.classifier = nn.Sequential(
            nn.Linear(acoustic_dim + linguistic_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def _freeze_backbones(self):
        for param in self.acoustic.backbone.parameters():
            param.requires_grad = False
        for param in self.acoustic.backbone.layer4.parameters():
            param.requires_grad = True

        for param in self.linguistic.transformer.parameters():
            param.requires_grad = False
        for layer in self.linguistic.transformer.transformer.layer[-2:]:
            for param in layer.parameters():
                param.requires_grad = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, spec_tensor, text_list, device):
        ac_vec = self.acoustic(spec_tensor)
        ling_vec = self.linguistic(text_list, device=device)
        fused = torch.cat([ac_vec, ling_vec], dim=1)
        return self.classifier(fused)


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss, all_preds, all_labels = 0.0, [], []
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for spec_tensor, texts, labels in loader:
            spec_tensor, labels = spec_tensor.to(device), labels.to(device)
            logits = model(spec_tensor, texts, device)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return avg_loss, acc, f1


def train_fold(train_df, val_df, device, fold_idx):
    train_ds = PatientDataset(train_df, ACOUSTIC_DATA_DIR, augment=True)
    val_ds = PatientDataset(val_df, ACOUSTIC_DATA_DIR, augment=False)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=4, shuffle=True, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=4, shuffle=False, collate_fn=collate_fn
    )

    model = MultimodalClassifier().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, N_EPOCHS + 1):
        train_loss, train_acc, _ = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, device, criterion)

        print(
            f"  Fold {fold_idx} | Epoch {epoch:02d} | "
            f"train_loss={train_loss:.3f} train_acc={train_acc:.2f} | "
            f"val_loss={val_loss:.3f} val_acc={val_acc:.2f} val_f1={val_f1:.2f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  Fold {fold_idx}: early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    val_loss, val_acc, val_f1 = run_epoch(model, val_loader, device, criterion)
    return model, val_acc, val_f1


def main():
    df = load_usable_data()
    print(f"Usable patients (non-empty transcript + spectrogram): {len(df)}")
    print(df["diagnosis"].value_counts())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_accs, fold_f1s = [], []
    best_overall_model, best_overall_acc = None, -1.0

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(df["patient_id"], df["label"]), start=1
    ):
        print(f"\n--- FOLD {fold_idx}/{N_FOLDS} ---")
        train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
        model, val_acc, val_f1 = train_fold(train_df, val_df, device, fold_idx)
        fold_accs.append(val_acc)
        fold_f1s.append(val_f1)

        if val_acc > best_overall_acc:
            best_overall_acc = val_acc
            best_overall_model = model

    print("\n================ CROSS-VALIDATION RESULTS ================")
    print(f"Per-fold accuracy: {[f'{a:.2f}' for a in fold_accs]}")
    print(f"Mean accuracy: {np.mean(fold_accs) * 100:.2f}% (+/- {np.std(fold_accs) * 100:.2f}%)")
    print(f"Mean F1: {np.mean(fold_f1s):.3f} (+/- {np.std(fold_f1s):.3f})")
    print("=============================================================")
    print(
        "\nNote: with only 40 labeled samples (5-8 per fold), these numbers "
        "carry wide uncertainty. Treat the mean as a rough signal, not a "
        "production-grade accuracy claim."
    )

    torch.save(best_overall_model.state_dict(), str(MODEL_SAVE_PATH))
    print(f"\nBest fold's model weights saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
