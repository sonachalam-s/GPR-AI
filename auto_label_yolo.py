"""
Batch auto-labeler for GPR B-scan images.

Uses hybrid hyperbola detection + material classification to generate YOLO labels:
0 = Metal
1 = Non-metal
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from hyperbola_detector import predict_main_hyperbola


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            yield p


def relabel_for_output(img_path: Path, src_root: Path, out_images: Path) -> Path:
    rel = img_path.relative_to(src_root)
    target = out_images / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-generate YOLO labels from GPR B-scans.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder with input images")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output dataset root")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model.pth"),
        help="Model path for model-assisted material classification",
    )
    parser.add_argument(
        "--disable-model",
        action="store_true",
        help="Disable model-assisted classification and use heuristics only",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="Only save labels for predictions with confidence >= this value",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy accepted images into output/images preserving relative paths",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Optional cap on number of scanned images (0 = no limit)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=200,
        help="Print progress every N scanned images",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src_root = args.input_dir
    out_root = args.output_dir

    if not src_root.exists():
        raise SystemExit(f"Input directory not found: {src_root}")

    labels_dir = out_root / "labels"
    images_dir = out_root / "images"
    labels_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    labeled = 0
    rejected_low_conf = 0
    rejected_no_hyperbola = 0

    for img_path in find_images(src_root):
        if args.max_images > 0 and total >= args.max_images:
            break

        total += 1
        pred = predict_main_hyperbola(
            img_path,
            model_path=args.model_path,
            disable_model=args.disable_model,
        )

        if pred is None:
            rejected_no_hyperbola += 1
            continue

        confidence = float(pred["confidence"])
        if confidence < float(args.min_confidence):
            rejected_low_conf += 1
            continue

        rel = img_path.relative_to(src_root)
        label_path = (labels_dir / rel).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(str(pred["yolo"]) + "\n", encoding="utf-8")

        if args.copy_images:
            dest = relabel_for_output(img_path, src_root, images_dir)
            shutil.copy2(img_path, dest)

        labeled += 1

        if args.progress_every > 0 and total % args.progress_every == 0:
            print(
                f"Progress: scanned={total}, labeled={labeled}, "
                f"no_hyperbola={rejected_no_hyperbola}, low_conf={rejected_low_conf}"
            )

    print(f"Total images scanned: {total}")
    print(f"Labeled (accepted): {labeled}")
    print(f"Rejected (no valid hyperbola): {rejected_no_hyperbola}")
    print(f"Rejected (low confidence): {rejected_low_conf}")
    print(f"Labels folder: {labels_dir}")
    if args.copy_images:
        print(f"Images folder: {images_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
