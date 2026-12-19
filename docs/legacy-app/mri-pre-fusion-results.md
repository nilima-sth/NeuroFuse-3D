# ResNet34 and DenseNet121: MRI Results Before Fusion

Documented: 14 September 2026

Evidence: metadata stored in the model checkpoints supplied with this repository.

## 1. Verified pre-fusion results

Before clinical-feature fusion, the saved **3D ResNet34 checkpoint achieved 66.94% validation accuracy**, and the saved **3D DenseNet121 checkpoint achieved 69.42% validation accuracy**.

| Standalone MRI model | Validation accuracy | Validation macro AUC | Stored epoch value |
|---|---:|---:|---:|
| 3D ResNet34 | **66.94%** | **0.8366** | 19 |
| 3D DenseNet121 | **69.42%** | **0.8622** | 25 |

These are the `val_accuracy` and `val_macro_auc` values recorded in the saved `best_auc` checkpoints. They are **validation metrics, not standalone test-set metrics**. The checkpoint names indicate AUC-oriented checkpoint selection; these accuracies should not be described as the highest accuracy achieved across all training epochs without the full training history. Epoch values are reproduced as stored; zero-based versus one-based numbering was not verified.

Exact recorded values:

| Checkpoint field | ResNet34 | DenseNet121 |
|---|---:|---:|
| `val_accuracy` | 0.6694214876033058 | 0.6942148760330579 |
| `val_macro_auc` | 0.8366299201793348 | 0.8622066339832449 |

DenseNet121's recorded validation accuracy is approximately **2.48 percentage points higher**, and its recorded validation macro AUC is approximately **0.0256 higher**. This is a descriptive comparison of the saved metrics; it does not establish statistical significance.

## 2. What “before fusion” means

The standalone CNN stage takes a preprocessed MRI volume and outputs probabilities for three classes:

1. Non-Demented (`0_Non_Demented` in checkpoint metadata).
2. Early Impairment (`1_Early_Impairment`).
3. Moderate/Severe (`2_Moderate_Severe`).

The current architecture definitions use MONAI's three-dimensional ResNet34 and DenseNet121, with one input channel and three output classes. The current inference code accepts a preprocessed `96 × 96 × 96` volume and applies softmax to the CNN outputs.

```text
Standalone MRI stage:
MRI volume → ResNet34 OR DenseNet121 → three class probabilities

Clinical fusion stage:
CNN probabilities + clinical features → backbone-specific XGBoost → final probabilities
```

In this implementation, fusion combines the probabilities from an individual CNN with clinical features. It does not combine ResNet34 and DenseNet121 into one CNN ensemble. Each backbone has its own fusion model.

Sources: [CNN architecture definitions](../ml/mri/models/cnn_architectures.py) and [MRI inference implementation](../ml/mri/inference.py).

## 3. Training configuration preserved in both checkpoints

Both checkpoints store the following configuration values:

| Setting | Recorded value |
|---|---|
| Training data directory | `preprocessed_v4_clean` |
| Training output directory | `results_v4_clean` |
| Configured epochs | 30 |
| Batch size | 4 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Data-loader workers | 4 |
| Validation split | 0.15 |
| Test split | 0.15 |
| Random seed | 42 |
| Model list | `['DenseNet121', 'ResNet34']` |

These are saved configuration values, not a reconstructed training log. The configured validation and test fractions imply a remaining 70% for training if those partitions were applied directly. Exact split membership, sample counts, and subject-level separation cannot be established from these fields alone. The historical directory names do not establish that the original training directories are available in this checkout.

## 4. Keep standalone and fusion results separate

The repository also contains the following **post-fusion test results**:

| Pipeline | Evaluation partition | Accuracy | Weighted F1 | Macro AUC | Reported test rows |
|---|---|---:|---:|---:|---:|
| ResNet34 probabilities + clinical features + XGBoost | Fusion test set | 77.64% | 0.7712 | 0.8986 | 161 |
| DenseNet121 probabilities + clinical features + XGBoost | Fusion test set | 76.40% | 0.7630 | 0.8929 | 161 |

Both fusion reports list 642 training rows and 161 test rows, and set `exclude_cdr_features` to `true`. Their feature lists contain three CNN probabilities plus clinical variables such as age, sex, education, APOE, MMSE, and other recorded assessments.

Sources: [ResNet34 fusion report](../ml/mri/final_models/resnet34/fusion_report.json) and [DenseNet121 fusion report](../ml/mri/final_models/densenet121/fusion_report.json).

**Do not label 77.64% and 76.40% as pre-fusion CNN accuracy.** Those values belong to the fused pipelines. Likewise, subtracting the standalone validation accuracies from the fusion test accuracies does not provide a controlled measurement of the benefit of fusion: the reported evaluation partitions differ. A valid fusion ablation requires evaluating both stages on the same held-out cases and labels.

## 5. Evidence and verification method

The pre-fusion values were read directly from:

- [ResNet34_best_auc.pth](../ml/mri/final_models/resnet34/ResNet34_best_auc.pth)
- [DenseNet121_best_auc.pth](../ml/mri/final_models/densenet121/DenseNet121_best_auc.pth)

The checkpoint archives contain a `data.pkl` metadata stream alongside tensor storage. This documentation was prepared by inspecting that stream with Python's `zipfile` and `pickletools`, without executing pickle contents or rerunning inference. Consequently, the values are verified as **saved checkpoint metadata**, not independently recomputed evaluation results.

To reproduce the extraction from the repository root:

```python
from pathlib import Path
import pickletools
import zipfile

fields = {"epoch", "val_accuracy", "val_macro_auc"}
memo_ops = {"BINPUT", "LONG_BINPUT", "MEMOIZE"}
scalar_ops = {"BININT", "BININT1", "BININT2", "BINFLOAT", "INT", "FLOAT"}

for path in sorted(Path("ml/mri/final_models").glob("*/*_best_auc.pth")):
    with zipfile.ZipFile(path) as archive:
        metadata = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        operations = list(pickletools.genops(archive.read(metadata)))
    values = {}
    for i, (_, argument, _) in enumerate(operations):
        if not isinstance(argument, str) or argument not in fields:
            continue
        j = i + 1
        while operations[j][0].name in memo_ops:
            j += 1
        operation, value, _ = operations[j]
        if operation.name not in scalar_ops:
            raise ValueError(f"Unexpected encoding for {argument}: {operation.name}")
        values[argument] = value
    assert set(values) == fields, f"Missing metadata in {path}"
    print(path, values)
```

This extractor targets the scalar metadata layout of these supplied checkpoints; it is not a general-purpose checkpoint loader.

## 6. What is not established by the available evidence

The inspected artifacts do not provide a standalone CNN test accuracy, standalone confusion matrix, per-class precision/recall/F1, full epoch history, or confidence intervals. The CNN probability CSV paths referenced by the fusion reports (`oof_probabilities/resnet.csv` and `oof_probabilities/densenet.csv`) were not found in this checkout. Their names alone do not verify how out-of-fold predictions were produced.

To independently reproduce the standalone scores or make a controlled before/after fusion comparison, recover the original evaluation split identifiers, true labels, preprocessing configuration, and either per-case CNN predictions or the evaluation data and script.

## 7. Report-ready wording

> Prior to clinical-feature fusion, the saved 3D ResNet34 and 3D DenseNet121 checkpoints recorded validation accuracies of 66.94% and 69.42%, respectively. Their validation macro AUC values were 0.8366 and 0.8622. These values were extracted from the metadata of the saved best-AUC checkpoints. DenseNet121 recorded the higher standalone validation accuracy by 2.48 percentage points. The subsequently reported fusion accuracies of 77.64% for the ResNet34-based pipeline and 76.40% for the DenseNet121-based pipeline were measured on a fusion test set and should be reported separately rather than interpreted as a same-partition improvement over the standalone validation results.
