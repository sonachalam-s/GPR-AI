"""
Compare hybrid detector vs trained YOLO detector on a labeled evaluation set.

Evaluation folder format (YOLO):
  images/**
  labels/**   (one object per image expected for this task)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image

from hyperbola_detector import predict_main_hyperbola

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare hybrid detector vs YOLO on eval data.")
    parser.add_argument("--eval-root", type=Path, required=True, help="Folder with images/ and labels/")
    parser.add_argument("--yolo-model", type=Path, required=True, help="Path to YOLO .pt weights")
    parser.add_argument("--hybrid-model", type=Path, default=Path("model.pth"))
    parser.add_argument("--disable-hybrid-model", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


def yolo_to_xyxy(line: str, width: int, height: int) -> Optional[Tuple[int, Tuple[float, float, float, float]]]:
    parts = line.strip().split()
    if len(parts) != 5:
        return None

    cls = int(float(parts[0]))
    xc = float(parts[1]) * width
    yc = float(parts[2]) * height
    bw = float(parts[3]) * width
    bh = float(parts[4]) * height

    x1 = xc - bw / 2.0
    y1 = yc - bh / 2.0
    x2 = xc + bw / 2.0
    y2 = yc + bh / 2.0
    return cls, (x1, y1, x2, y2)


def find_eval_pairs(eval_root: Path):
    images_root = eval_root / "images"
    labels_root = eval_root / "labels"
    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError(
            f"Expected images/ and labels/ under {eval_root}. "
            f"Found images={images_root.exists()}, labels={labels_root.exists()}"
        )

    for img in images_root.rglob("*"):
        if not img.is_file() or img.suffix.lower() not in VALID_EXTS:
            continue
        rel = img.relative_to(images_root)
        lbl = (labels_root / rel).with_suffix(".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            yield img, lbl


def summarize(name: str, stats: Dict[str, float]) -> None:
    n = int(stats["n"])
    if n == 0:
        print(f"{name}: no valid samples")
        return

    cls_acc = stats["cls_correct"] / n
    iou_mean = stats["iou_sum"] / n
    iou50 = stats["iou50"] / n
    print(f"{name} class accuracy: {cls_acc:.4f}")
    print(f"{name} mean IoU:       {iou_mean:.4f}")
    print(f"{name} IoU>=0.50:      {iou50:.4f}")


def main() -> int:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise SystemExit(
            "ultralytics is not installed. Install with: pip install ultralytics\n"
            f"Details: {exc}"
        )

    yolo = YOLO(str(args.yolo_model))

    hybrid_stats = {"n": 0.0, "cls_correct": 0.0, "iou_sum": 0.0, "iou50": 0.0}
    yolo_stats = {"n": 0.0, "cls_correct": 0.0, "iou_sum": 0.0, "iou50": 0.0}

    scanned = 0
    for img_path, lbl_path in find_eval_pairs(args.eval_root):
        if args.max_images > 0 and scanned >= args.max_images:
            break
        scanned += 1

        with Image.open(img_path) as im:
            width, height = im.size

        gt_line = lbl_path.read_text(encoding="utf-8").strip().splitlines()[0]
        gt = yolo_to_xyxy(gt_line, width=width, height=height)
        if gt is None:
            continue
        gt_cls, gt_box = gt

        # Hybrid prediction
        hp = predict_main_hyperbola(
            img_path,
            model_path=args.hybrid_model,
            disable_model=args.disable_hybrid_model,
        )
        if hp is not None:
            hx1, hy1, hx2, hy2 = hp["bbox"]
            h_cls = int(hp["class_id"])
            h_iou = iou_xyxy((float(hx1), float(hy1), float(hx2), float(hy2)), gt_box)
            hybrid_stats["n"] += 1
            hybrid_stats["cls_correct"] += 1 if h_cls == gt_cls else 0
            hybrid_stats["iou_sum"] += h_iou
            hybrid_stats["iou50"] += 1 if h_iou >= 0.5 else 0

        # YOLO prediction
        pred = yolo(str(img_path), verbose=False)[0]
        if pred.boxes is not None and len(pred.boxes) > 0:
            boxes = pred.boxes
            conf_idx = int(boxes.conf.argmax().item())
            box_xyxy = boxes.xyxy[conf_idx].tolist()
            y_cls = int(boxes.cls[conf_idx].item())
            y_iou = iou_xyxy((float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3])), gt_box)
            yolo_stats["n"] += 1
            yolo_stats["cls_correct"] += 1 if y_cls == gt_cls else 0
            yolo_stats["iou_sum"] += y_iou
            yolo_stats["iou50"] += 1 if y_iou >= 0.5 else 0

    print(f"Evaluated samples: {scanned}")
    summarize("Hybrid", hybrid_stats)
    summarize("YOLO", yolo_stats)

    if hybrid_stats["n"] > 0 and yolo_stats["n"] > 0:
        hy_iou = hybrid_stats["iou_sum"] / hybrid_stats["n"]
        yo_iou = yolo_stats["iou_sum"] / yolo_stats["n"]
        if yo_iou > hy_iou:
            print("Winner by mean IoU: YOLO")
        elif hy_iou > yo_iou:
            print("Winner by mean IoU: Hybrid")
        else:
            print("Winner by mean IoU: tie")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
