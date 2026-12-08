"""
Train a YOLO detector for main GPR hyperbola localization + material class.

Expected input dataset format:
  <dataset_root>/images/**/*.jpg|png|...
  <dataset_root>/labels/**/*.txt

Each label file should contain one YOLO line:
  <class_id> <x_center> <y_center> <width> <height>
where class_id: 0=Metal, 1=Non-metal.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import List, Tuple

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO detector on GPR auto-labeled data.")
    parser.add_argument("--dataset-root", type=Path, default=Path("staging_auto_yolo"))
    parser.add_argument("--output-root", type=Path, default=Path("yolo_dataset"))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="yolo_runs")
    parser.add_argument("--name", type=str, default="gpr_hyperbola")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare split + data.yaml")
    return parser.parse_args()


def _find_pairs(dataset_root: Path) -> List[Tuple[Path, Path, Path]]:
    """Return list of (image_path, label_path, relative_path_without_suffix)."""
    images_root = dataset_root / "images"
    labels_root = dataset_root / "labels"
    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError(
            f"Expected images/ and labels/ under {dataset_root}. "
            f"Found images={images_root.exists()}, labels={labels_root.exists()}"
        )

    pairs: List[Tuple[Path, Path, Path]] = []
    for img in images_root.rglob("*"):
        if not img.is_file() or img.suffix.lower() not in VALID_EXTS:
            continue
        rel = img.relative_to(images_root)
        lbl = (labels_root / rel).with_suffix(".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            pairs.append((img, lbl, rel.with_suffix("")))

    return pairs


def _copy_pairs(pairs: List[Tuple[Path, Path, Path]], out_root: Path, split: str) -> None:
    for img, lbl, rel_no_suffix in pairs:
        out_img = out_root / "images" / split / rel_no_suffix.with_suffix(img.suffix)
        out_lbl = out_root / "labels" / split / rel_no_suffix.with_suffix(".txt")
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out_img)
        shutil.copy2(lbl, out_lbl)


def _write_data_yaml(out_root: Path) -> Path:
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {out_root.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 2",
                "names:",
                "  0: metal",
                "  1: non-metal",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yaml


def _device_arg(device: str) -> str | int:
    if device != "auto":
        return device

    try:
        import torch

        if torch.cuda.is_available():
            return 0
        return "cpu"
    except Exception:
        return "cpu"


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    pairs = _find_pairs(args.dataset_root)
    if len(pairs) < 20:
        raise SystemExit(
            f"Not enough labeled samples to train YOLO (found {len(pairs)}). "
            "Generate more labels first with auto_label_yolo.py."
        )

    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_split))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    if not train_pairs:
        raise SystemExit("Training split is empty. Reduce --val-split or add more data.")

    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    _copy_pairs(train_pairs, args.output_root, split="train")
    _copy_pairs(val_pairs, args.output_root, split="val")
    data_yaml = _write_data_yaml(args.output_root)

    print(f"Prepared YOLO dataset at: {args.output_root}")
    print(f"Train samples: {len(train_pairs)}")
    print(f"Val samples:   {len(val_pairs)}")
    print(f"Data YAML:     {data_yaml}")

    if args.prepare_only:
        print("Preparation complete (--prepare-only).")
        return 0

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise SystemExit(
            "ultralytics is not installed. Install with: pip install ultralytics\n"
            f"Details: {exc}"
        )

    model = YOLO(args.model)
    train_result = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=_device_arg(args.device),
        project=args.project,
        name=args.name,
        workers=args.workers,
        exist_ok=args.exist_ok,
        verbose=True,
    )

    print("Training finished.")
    print(f"Run directory: {train_result.save_dir}")

    try:
        metrics = model.val(data=str(data_yaml), split="val", device=_device_arg(args.device), verbose=False)
        box = getattr(metrics, "box", None)
        if box is not None:
            print(f"Val mAP50:    {float(box.map50):.4f}")
            print(f"Val mAP50-95: {float(box.map):.4f}")
    except Exception as exc:
        print(f"Validation summary skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
