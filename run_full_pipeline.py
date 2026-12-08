"""
Run the full GPR detection training workflow in one command:
1) Auto-label images in YOLO format
2) Train YOLO detector
3) Compare hybrid detector vs YOLO on validation data

This script orchestrates existing project scripts and forwards key options.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command GPR training + evaluation pipeline.")

    # Global behavior
    parser.add_argument("--print-only", action="store_true", help="Print commands without executing")
    parser.add_argument("--skip-auto-label", action="store_true", help="Skip auto-label step")
    parser.add_argument("--skip-train", action="store_true", help="Skip YOLO training step")
    parser.add_argument("--skip-compare", action="store_true", help="Skip comparison step")

    # Data paths
    parser.add_argument("--input-dir", type=Path, default=Path("staging"), help="Input images for auto-labeling")
    parser.add_argument("--auto-label-out", type=Path, default=Path("staging_auto_yolo"), help="Auto-label output root")
    parser.add_argument("--yolo-dataset", type=Path, default=Path("yolo_dataset"), help="Prepared YOLO dataset root")

    # Shared model options
    parser.add_argument("--hybrid-model", type=Path, default=Path("model.pth"), help="Classifier checkpoint for hybrid detector")
    parser.add_argument("--disable-hybrid-model", action="store_true", help="Disable model-assisted hybrid inference")

    # Auto-label options
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--max-images", type=int, default=0, help="Cap auto-label images (0 = all)")
    parser.add_argument("--progress-every", type=int, default=200)
    parser.add_argument("--copy-images", action="store_true", default=True)

    # Training options
    parser.add_argument("--yolo-model", type=str, default="yolov8n.pt")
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

    # Compare options
    parser.add_argument("--eval-root", type=Path, default=None, help="Eval root with images/ and labels/ (default: --yolo-dataset)")
    parser.add_argument("--yolo-weights", type=Path, default=None, help="YOLO weights path (default: auto-detect latest best.pt)")
    parser.add_argument("--compare-max-images", type=int, default=0)

    return parser.parse_args()


def run_cmd(cmd: List[str], print_only: bool) -> int:
    pretty = " ".join(f'"{x}"' if " " in x else x for x in cmd)
    print(f"\n$ {pretty}")
    if print_only:
        return 0

    proc = subprocess.run(cmd)
    return int(proc.returncode)


def find_latest_best(project: Path, run_name: str) -> Optional[Path]:
    search_roots = [
        project,
        Path("runs") / "detect" / project,
        Path("runs") / "detect",
    ]

    candidates = []
    for root in search_roots:
        if not root.exists():
            continue
        candidates.extend(root.glob(f"{run_name}*/weights/best.pt"))
        candidates.extend(root.glob("**/weights/best.pt"))

    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def main() -> int:
    args = parse_args()
    py = sys.executable

    # 1) Auto-label
    if not args.skip_auto_label:
        cmd = [
            py,
            "auto_label_yolo.py",
            "--input-dir",
            str(args.input_dir),
            "--output-dir",
            str(args.auto_label_out),
            "--model-path",
            str(args.hybrid_model),
            "--min-confidence",
            str(args.min_confidence),
            "--progress-every",
            str(args.progress_every),
        ]
        if args.max_images > 0:
            cmd += ["--max-images", str(args.max_images)]
        if args.copy_images:
            cmd += ["--copy-images"]
        if args.disable_hybrid_model:
            cmd += ["--disable-model"]

        rc = run_cmd(cmd, print_only=args.print_only)
        if rc != 0:
            print("Auto-label step failed.")
            return rc

    # 2) Train YOLO
    if not args.skip_train:
        cmd = [
            py,
            "train_yolo_detector.py",
            "--dataset-root",
            str(args.auto_label_out),
            "--output-root",
            str(args.yolo_dataset),
            "--model",
            args.yolo_model,
            "--epochs",
            str(args.epochs),
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--device",
            str(args.device),
            "--val-split",
            str(args.val_split),
            "--seed",
            str(args.seed),
            "--project",
            str(args.project),
            "--name",
            str(args.name),
            "--workers",
            str(args.workers),
        ]
        if args.exist_ok:
            cmd += ["--exist-ok"]

        rc = run_cmd(cmd, print_only=args.print_only)
        if rc != 0:
            print("YOLO training step failed.")
            return rc

    # 3) Compare
    if not args.skip_compare:
        eval_root = args.eval_root or args.yolo_dataset
        yolo_weights = args.yolo_weights
        if yolo_weights is None:
            yolo_weights = find_latest_best(Path(args.project), args.name)

        if yolo_weights is None:
            print("Comparison skipped: could not locate YOLO weights (best.pt).")
            return 0

        cmd = [
            py,
            "compare_hybrid_vs_yolo.py",
            "--eval-root",
            str(eval_root),
            "--yolo-model",
            str(yolo_weights),
            "--hybrid-model",
            str(args.hybrid_model),
        ]
        if args.disable_hybrid_model:
            cmd += ["--disable-hybrid-model"]
        if args.compare_max_images > 0:
            cmd += ["--max-images", str(args.compare_max_images)]

        rc = run_cmd(cmd, print_only=args.print_only)
        if rc != 0:
            print("Comparison step failed.")
            return rc

    print("\nPipeline completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
