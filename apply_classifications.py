"""
Apply Classifications to Dataset
=================================
Move classified images from staging to final dataset structure.

Usage:
    python apply_classifications.py --staging ./staging --dataset ./dataset
"""

import argparse
import json
import shutil
from pathlib import Path

MAIN_CLASSES = ["metal_rods", "metal_pipes", "pvc_pipe", "chemicals", "miscellaneous"]
SUB_CLASSES = ["live_wire", "non_live_wire", "void", "water_body", "roots"]


def create_dataset_structure(dataset_dir: Path) -> None:
    """Create expected folder structure."""
    for cls in MAIN_CLASSES:
        (dataset_dir / cls).mkdir(parents=True, exist_ok=True)

    for sub in SUB_CLASSES:
        (dataset_dir / "miscellaneous" / sub).mkdir(parents=True, exist_ok=True)


def apply_classifications(staging_dir: Path, dataset_dir: Path) -> None:
    """Move classified images to dataset folders."""
    progress_file = staging_dir / ".progress.json"

    if not progress_file.exists():
        print("❌ No classifications found. Run interactive_classifier.py first.")
        return

    classifications = json.loads(progress_file.read_text())

    if not classifications:
        print("❌ No classifications recorded.")
        return

    create_dataset_structure(dataset_dir)

    moved = 0
    skipped = 0

    for filename, class_path in classifications.items():
        src = staging_dir / filename

        if not src.exists():
            print(f"⚠ Source not found: {filename}")
            skipped += 1
            continue

        dest_dir = dataset_dir / class_path
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename

        # Avoid overwriting
        if dest.exists():
            base, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
            counter = 1
            while dest.exists():
                new_name = f"{base}_{counter}.{ext}" if ext else f"{base}_{counter}"
                dest = dest_dir / new_name
                counter += 1

        shutil.move(str(src), str(dest))
        print(f"✅ {filename} → {class_path}/")
        moved += 1

    print(f"\n📊 Results:")
    print(f"  Moved:   {moved}")
    print(f"  Skipped: {skipped}")
    print(f"\n✅ Images organized in: {dataset_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply classifications to dataset")
    parser.add_argument("--staging", type=Path, default=Path("staging"),
                        help="Staging directory")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"),
                        help="Target dataset directory")

    args = parser.parse_args()

    if not args.staging.exists():
        print(f"❌ Staging directory not found: {args.staging}")
        return

    apply_classifications(args.staging, args.dataset)


if __name__ == "__main__":
    main()
