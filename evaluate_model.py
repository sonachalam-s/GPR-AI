"""Evaluate model.pth on the dataset with core classification and calibration metrics."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from gpr_model import IMG_SIZE, MAIN_CLASSES, GPRConvNeXt, build_gpr_3ch
from gpr_model import build_model_from_checkpoint

DATASET_DIR = Path("dataset")
MODEL_PATH = Path("model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_samples(dataset_dir: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for idx, class_name in enumerate(MAIN_CLASSES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            continue
        if class_name == "miscellaneous":
            files = [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        else:
            files = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        samples.extend((p, idx) for p in files)
    return samples


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == labels).astype(np.float32)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(acc[mask]))
            bin_conf = float(np.mean(conf[mask]))
            ece += (np.sum(mask) / len(conf)) * abs(bin_acc - bin_conf)
    return float(ece)


def load_model(path: Path) -> torch.nn.Module:
    model, architecture = build_model_from_checkpoint(path, map_location=DEVICE)
    model.to(DEVICE).eval()
    print(f"Loaded checkpoint architecture: {architecture}")
    return model


def preprocess(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("L")
    x = build_gpr_3ch(image, size=IMG_SIZE)
    return x.unsqueeze(0).to(DEVICE)


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    samples = collect_samples(DATASET_DIR)
    if not samples:
        print("No samples found under dataset/.")
        return

    model = load_model(MODEL_PATH)

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[np.ndarray] = []

    with torch.no_grad():
        for path, label in samples:
            logits = model(preprocess(path))
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred = int(np.argmax(probs))

            y_true.append(label)
            y_pred.append(pred)
            y_prob.append(probs)

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_prob_arr = np.asarray(y_prob)

    acc = accuracy_score(y_true_arr, y_pred_arr)
    macro_p = precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    macro_r = recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(MAIN_CLASSES))))

    try:
        auc_ovr = roc_auc_score(
            y_true_arr,
            y_prob_arr,
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auc_ovr = float("nan")

    one_hot = np.eye(len(MAIN_CLASSES))[y_true_arr]
    brier_per_class = []
    for i in range(len(MAIN_CLASSES)):
        brier_per_class.append(brier_score_loss(one_hot[:, i], y_prob_arr[:, i]))
    brier = float(np.mean(brier_per_class))

    ece = ece_score(y_prob_arr, y_true_arr, n_bins=15)

    print("=" * 72)
    print("GPR Evaluation Summary")
    print("=" * 72)
    print(f"Samples          : {len(samples)}")
    print(f"Top-1 Accuracy   : {acc:.4f}")
    print(f"Macro Precision  : {macro_p:.4f}")
    print(f"Macro Recall     : {macro_r:.4f}")
    print(f"Macro F1         : {macro_f1:.4f}")
    print(f"Macro AUROC OVR  : {auc_ovr:.4f}")
    print(f"Brier Score      : {brier:.4f}")
    print(f"ECE (15 bins)    : {ece:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    print("\nPer-class report")
    print(
        classification_report(
            y_true_arr,
            y_pred_arr,
            labels=list(range(len(MAIN_CLASSES))),
            target_names=MAIN_CLASSES,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
