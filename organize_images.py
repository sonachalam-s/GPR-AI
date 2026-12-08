"""
Interactive GPR Image Organizer
================================
Helps you sort and organize GPR B-scan images into the correct dataset folder structure.

Usage:
    # Mode 1: Auto-organize from filenames
    python organize_images.py --mode auto --source /path/to/images

    # Mode 2: Interactive classification (view each image and categorize)
    python organize_images.py --mode interactive --source /path/to/images

    # Mode 3: Batch move (move files from one folder to subfolders by pattern)
    python organize_images.py --mode batch --source /path/to/images --pattern "metal_rod"
"""

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAIN_CLASSES = ["metal_rods", "metal_pipes", "pvc_pipe", "chemicals", "miscellaneous"]
SUB_CLASSES = ["live_wire", "non_live_wire", "void", "water_body", "roots"]

# Filename patterns to auto-detect class
PATTERNS: Dict[str, str] = {
    # Metal Rods
    "rod": "metal_rods",
    "metal_rod": "metal_rods",
    "rods": "metal_rods",
    # Metal Pipes
    "metal_pipe": "metal_pipes",
    "pipe": "metal_pipes",
    "pipes": "metal_pipes",
    # PVC Pipes
    "pvc": "pvc_pipe",
    "pvc_pipe": "pvc_pipe",
    # Chemicals
    "chemical": "chemicals",
    "chemical_tube": "chemicals",
    # Miscellaneous subtypes
    "void": "miscellaneous/void",
    "root": "miscellaneous/roots",
    "roots": "miscellaneous/roots",
    "water": "miscellaneous/water_body",
    "live_wire": "miscellaneous/live_wire",
    "live": "miscellaneous/live_wire",
    "non_live": "miscellaneous/non_live_wire",
}


def create_dataset_structure(base_dir: Path) -> None:
    """Create the expected dataset folder structure."""
    for cls in MAIN_CLASSES:
        (base_dir / cls).mkdir(parents=True, exist_ok=True)

    for sub in SUB_CLASSES:
        (base_dir / "miscellaneous" / sub).mkdir(parents=True, exist_ok=True)

    print(f"✅ Created dataset structure in: {base_dir}")


def detect_class_from_filename(filename: str) -> Optional[str]:
    """Try to detect class from filename patterns."""
    filename_lower = filename.lower()

    for pattern, class_path in PATTERNS.items():
        if pattern in filename_lower:
            return class_path

    return None


def auto_organize(source_dir: Path, dataset_dir: Path) -> None:
    """Automatically organize images based on filename patterns."""
    create_dataset_structure(dataset_dir)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [f for f in source_dir.iterdir() if f.is_file() and f.suffix.lower() in image_exts]

    if not images:
        print(f"⚠ No images found in {source_dir}")
        return

    organized = 0
    unmatched = []

    for img_path in images:
        detected_class = detect_class_from_filename(img_path.name)

        if detected_class:
            dest_dir = dataset_dir / detected_class
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / img_path.name

            shutil.copy2(img_path, dest)
            print(f"✅ {img_path.name} → {detected_class}/")
            organized += 1
        else:
            unmatched.append(img_path.name)

    print(f"\n📊 Organized: {organized}/{len(images)}")
    if unmatched:
        print(f"\n⚠ Unmatched ({len(unmatched)}):")
        for name in unmatched[:10]:
            print(f"  - {name}")
        if len(unmatched) > 10:
            print(f"  ... and {len(unmatched) - 10} more")


def interactive_organize(source_dir: Path, dataset_dir: Path) -> None:
    """Interactively classify images one by one."""
    create_dataset_structure(dataset_dir)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted([f for f in source_dir.iterdir() if f.is_file() and f.suffix.lower() in image_exts])

    if not images:
        print(f"⚠ No images found in {source_dir}")
        return

    print(f"Found {len(images)} images. Interactive classification mode.\n")
    print("Available classes:")
    for i, cls in enumerate(MAIN_CLASSES, 1):
        print(f"  {i}: {cls}")
    print(f"  0: Skip")
    print()

    organized = 0

    for idx, img_path in enumerate(images, 1):
        print(f"\n[{idx}/{len(images)}] {img_path.name}")
        print(f"Size: {img_path.stat().st_size / 1024:.1f} KB")

        # Auto-detect hint
        hint = detect_class_from_filename(img_path.name)
        if hint:
            hint_cls = hint.split("/")[0]
            hint_num = MAIN_CLASSES.index(hint_cls) + 1 if hint_cls in MAIN_CLASSES else None
            print(f"💡 Hint: {hint} (option {hint_num})")

        while True:
            try:
                choice = input("Enter class number (0 to skip): ").strip()
                choice_num = int(choice)

                if choice_num == 0:
                    break
                elif 1 <= choice_num <= len(MAIN_CLASSES):
                    cls = MAIN_CLASSES[choice_num - 1]

                    if cls == "miscellaneous":
                        print(f"  Sub-classes in {cls}:")
                        for j, sub in enumerate(SUB_CLASSES, 1):
                            print(f"    {j}: {sub}")

                        while True:
                            try:
                                sub_choice = input("  Enter sub-class number: ").strip()
                                sub_num = int(sub_choice)
                                if 1 <= sub_num <= len(SUB_CLASSES):
                                    sub_cls = SUB_CLASSES[sub_num - 1]
                                    dest_dir = dataset_dir / "miscellaneous" / sub_cls
                                    break
                                else:
                                    print("  Invalid choice. Try again.")
                            except ValueError:
                                print("  Invalid choice. Try again.")
                        dest_dir.mkdir(parents=True, exist_ok=True)
                    else:
                        dest_dir = dataset_dir / cls
                        dest_dir.mkdir(parents=True, exist_ok=True)

                    dest = dest_dir / img_path.name
                    shutil.copy2(img_path, dest)
                    print(f"✅ Saved to {dest}")
                    organized += 1
                    break
                else:
                    print("Invalid choice. Try again.")
            except ValueError:
                print("Invalid input. Try again.")

    print(f"\n📊 Organized: {organized}/{len(images)}")


def batch_move(source_dir: Path, dataset_dir: Path, pattern: str) -> None:
    """Batch move files matching a pattern to a class folder."""
    create_dataset_structure(dataset_dir)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [f for f in source_dir.iterdir() if f.is_file() and f.suffix.lower() in image_exts]

    matching = [img for img in images if pattern.lower() in img.name.lower()]

    if not matching:
        print(f"⚠ No images matching '{pattern}' found in {source_dir}")
        return

    print(f"Found {len(matching)} images matching '{pattern}'")
    print("Available classes:")
    for i, cls in enumerate(MAIN_CLASSES, 1):
        print(f"  {i}: {cls}")

    while True:
        try:
            choice = int(input("Enter target class number: ").strip())
            if 1 <= choice <= len(MAIN_CLASSES):
                target_cls = MAIN_CLASSES[choice - 1]
                dest_dir = dataset_dir / target_cls
                dest_dir.mkdir(parents=True, exist_ok=True)

                for img_path in matching:
                    dest = dest_dir / img_path.name
                    shutil.copy2(img_path, dest)
                    print(f"✅ {img_path.name}")

                print(f"\n📊 Moved {len(matching)} images to {target_cls}/")
                break
            else:
                print("Invalid choice. Try again.")
        except ValueError:
            print("Invalid input. Try again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize GPR images into dataset structure")
    parser.add_argument("--mode", choices=["auto", "interactive", "batch"], default="interactive",
                        help="Organization mode (default: interactive)")
    parser.add_argument("--source", type=Path, required=True,
                        help="Source directory with unorganized images")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"),
                        help="Target dataset directory (default: dataset/)")
    parser.add_argument("--pattern", type=str,
                        help="Pattern to match for batch mode (e.g., 'metal_rod')")

    args = parser.parse_args()

    if not args.source.exists():
        print(f"❌ Source directory not found: {args.source}")
        return

    print(f"📂 Source: {args.source}")
    print(f"📂 Dataset: {args.dataset}")
    print(f"🔧 Mode: {args.mode}\n")

    if args.mode == "auto":
        auto_organize(args.source, args.dataset)
    elif args.mode == "interactive":
        interactive_organize(args.source, args.dataset)
    elif args.mode == "batch":
        if not args.pattern:
            print("❌ --pattern is required for batch mode")
            return
        batch_move(args.source, args.dataset, args.pattern)


if __name__ == "__main__":
    main()
