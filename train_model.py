"""Train a robust GPR B-scan classifier with transfer learning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from gpr_model import (
    IMG_SIZE,
    MAIN_CLASSES,
    GPRConvNeXt,
    build_gpr_3ch,
    physics_aware_augment,
    save_checkpoint,
    set_seed,
)

DATASET_DIR = Path("dataset")
MODEL_OUT = Path("model.pth")

BATCH_SIZE = 16
HEAD_EPOCHS = 6
FINETUNE_EPOCHS = 34
WEIGHT_DECAY = 1e-4
HEAD_LR = 1e-4
FULL_LR = 2e-5
PATIENCE = 10
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class GPRDataset(Dataset):
    """Single-head 5-class dataset built from the expected directory structure."""

    def __init__(self, samples: List[Tuple[Path, int]], training: bool):
        self.samples = samples
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L")
        x = build_gpr_3ch(img, size=IMG_SIZE)
        if self.training:
            x = physics_aware_augment(x)
        return x, label


def collect_samples(dataset_dir: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []

    for label, class_name in enumerate(MAIN_CLASSES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            continue

        if class_name == "miscellaneous":
            # Train as a single 5-class problem by folding misc subfolders into one label.
            for file_path in class_dir.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in IMG_EXTS:
                    samples.append((file_path, label))
        else:
            for file_path in class_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in IMG_EXTS:
                    samples.append((file_path, label))

    return samples


def stratified_split(
    samples: List[Tuple[Path, int]], val_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    rng = np.random.default_rng(seed)

    by_class: List[List[Tuple[Path, int]]] = [[] for _ in MAIN_CLASSES]
    for item in samples:
        by_class[item[1]].append(item)

    train_split: List[Tuple[Path, int]] = []
    val_split: List[Tuple[Path, int]] = []

    for class_samples in by_class:
        if not class_samples:
            continue
        idx = np.arange(len(class_samples))
        rng.shuffle(idx)
        n_val = max(1, int(len(class_samples) * val_ratio))
        val_idx = set(idx[:n_val].tolist())

        for i, sample in enumerate(class_samples):
            if i in val_idx:
                val_split.append(sample)
            else:
                train_split.append(sample)

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    return train_split, val_split


def compute_class_weights(samples: List[Tuple[Path, int]]) -> torch.Tensor:
    counts = Counter([label for _, label in samples])
    total = sum(counts.values())
    weights = []
    for i in range(len(MAIN_CLASSES)):
        c = counts.get(i, 1)
        weights.append(total / (len(MAIN_CLASSES) * c))
    return torch.tensor(weights, dtype=torch.float32)


def macro_f1_from_confusion(cm: torch.Tensor) -> float:
    f1_scores = []
    for i in range(cm.shape[0]):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        if tp == 0.0 and fp == 0.0 and fn == 0.0:
            continue
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
        f1_scores.append(f1)

    if not f1_scores:
        return 0.0
    return float(np.mean(f1_scores))


def evaluate(model: nn.Module, loader: DataLoader) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    cm = torch.zeros((len(MAIN_CLASSES), len(MAIN_CLASSES)), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)

            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

            for t, p in zip(labels.cpu(), preds.cpu()):
                cm[int(t), int(p)] += 1

    acc = (100.0 * correct / max(1, total))
    f1 = macro_f1_from_confusion(cm)
    return acc, f1


def set_backbone_trainable(model: GPRConvNeXt, trainable: bool) -> None:
    for p in model.backbone.features.parameters():
        p.requires_grad = trainable


def train() -> None:
    set_seed(42)

    samples = collect_samples(DATASET_DIR)
    if len(samples) < 20:
        print("Not enough images found under dataset/. Add more data before training.")
        return

    train_samples, val_samples = stratified_split(samples, val_ratio=0.2, seed=42)

    train_ds = GPRDataset(train_samples, training=True)
    val_ds = GPRDataset(val_samples, training=False)

    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model = GPRConvNeXt(num_classes=len(MAIN_CLASSES), weights="DEFAULT").to(DEVICE)

    class_weights = compute_class_weights(train_samples).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    # Stage A: train classifier head only.
    set_backbone_trainable(model, trainable=False)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)

    total_epochs = HEAD_EPOCHS + FINETUNE_EPOCHS
    best_f1 = -1.0
    best_acc = 0.0
    bad_epochs = 0

    for epoch in range(1, total_epochs + 1):
        if epoch == HEAD_EPOCHS + 1:
            # Stage B: unfreeze backbone for full fine-tuning.
            set_backbone_trainable(model, trainable=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=FULL_LR, weight_decay=WEIGHT_DECAY)

        # Cosine LR over remaining epochs in each stage.
        if epoch <= HEAD_EPOCHS:
            stage_t = epoch / max(1, HEAD_EPOCHS)
            lr = HEAD_LR * 0.5 * (1 + np.cos(np.pi * stage_t))
        else:
            stage_epoch = epoch - HEAD_EPOCHS
            stage_t = stage_epoch / max(1, FINETUNE_EPOCHS)
            lr = FULL_LR * 0.5 * (1 + np.cos(np.pi * stage_t))

        for group in optimizer.param_groups:
            group["lr"] = float(lr)

        model.train()
        running_loss = 0.0

        for images, labels in train_dl:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())

        train_acc, train_f1 = evaluate(model, train_dl)
        val_acc, val_f1 = evaluate(model, val_dl)

        avg_loss = running_loss / max(1, len(train_dl))
        print(
            f"Epoch {epoch:03d}/{total_epochs} | "
            f"loss {avg_loss:.4f} | "
            f"train acc {train_acc:.1f}% | train macro-F1 {train_f1:.3f} | "
            f"val acc {val_acc:.1f}% | val macro-F1 {val_f1:.3f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            save_checkpoint(model, MODEL_OUT, best_score=best_f1)
            bad_epochs = 0
            print(f"Saved checkpoint with val macro-F1={best_f1:.3f} at {MODEL_OUT}")
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print("Early stopping triggered.")
            break

    print(f"Training complete. Best val acc={best_acc:.1f}% | best val macro-F1={best_f1:.3f}")


if __name__ == "__main__":
    train()
