"""
GPR Dataset Collector
=====================
Download and collect GPR images from Google Drive and local folders.

Usage:
    # Collect from Google Drive folder
    python collect_dataset.py --drive "https://drive.google.com/drive/folders/FOLDER_ID" --output ./raw_images

    # Collect from local desktop/folders
    python collect_dataset.py --local "C:/Users/YourName/Desktop/gpr_images" "D:/research/data" --output ./raw_images

    # Collect from both sources
    python collect_dataset.py --drive "FOLDER_LINK" --local "PATH1" "PATH2" --output ./raw_images
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import List, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA1 hash for duplicate detection."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _make_unique_name(img_path: Path) -> str:
    """Create a collision-safe filename based on source path and content hash."""
    src_key = str(img_path.resolve()).replace("\\", "/")
    key_hash = hashlib.sha1(src_key.encode("utf-8", errors="ignore")).hexdigest()[:10]
    data_hash = _file_sha1(img_path)[:10]
    stem = img_path.stem
    return f"{stem}__{key_hash}_{data_hash}{img_path.suffix.lower()}"


def collect_from_local_folders(source_dirs: List[Path], output_dir: Path, verbose: bool = True) -> int:
    """Recursively collect images from local directories."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    collected = 0
    duplicates = 0

    for source_dir in source_dirs:
        if not source_dir.exists():
            print(f"⚠ Source not found: {source_dir}")
            continue

        if verbose:
            print(f"\n📂 Scanning: {source_dir}")

        images = list(source_dir.rglob("*"))
        images = [f for f in images if f.is_file() and f.suffix.lower() in IMAGE_EXTS]

        if not images:
            print(f"   ⚠ No images found")
            continue

        for img_path in images:
            dest_name = _make_unique_name(img_path)
            dest = output_dir / dest_name

            # Exact duplicate of same source/content from previous runs.
            if dest.exists():
                duplicates += 1
                continue

            shutil.copy2(img_path, dest)
            collected += 1
            if verbose and collected % 10 == 0:
                print(f"   ✓ {collected} images collected...")

        print(f"   ✅ Found {len(images)} images, collected {collected} new so far, skipped {duplicates} duplicates")

    return collected


def setup_google_drive_download():
    """Check if gdown is available, install if needed."""
    try:
        import gdown
        return True
    except ImportError:
        print("⚠ gdown not installed. Installing...")
        try:
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])
            return True
        except Exception as e:
            print(f"❌ Failed to install gdown: {e}")
            return False


def collect_from_google_drive(folder_url: str, output_dir: Path) -> int:
    """Download all images from a Google Drive folder."""
    try:
        import gdown
    except ImportError:
        print("❌ gdown not available. Please install: pip install gdown")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract folder ID from URL
    if "folders/" in folder_url:
        folder_id = folder_url.split("folders/")[1].split("?")[0].split("&")[0]
    elif "id=" in folder_url:
        folder_id = folder_url.split("id=")[1].split("&")[0]
    else:
        print("❌ Invalid Google Drive URL. Use: https://drive.google.com/drive/folders/FOLDER_ID")
        return 0

    print(f"📥 Downloading from Google Drive folder: {folder_id}\n")

    try:
        # Download all files from folder (with use_cookies=False to avoid permission issues)
        gdown.download_folder(
            f"https://drive.google.com/drive/folders/{folder_id}",
            output=str(output_dir),
            quiet=False,
            use_cookies=False,
        )
        
        # Count images
        images = list(output_dir.rglob("*"))
        images = [f for f in images if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        
        print(f"\n✅ Downloaded {len(images)} images")
        return len(images)

    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\n💡 **MANUAL DOWNLOAD WORKAROUND** (for 50+ files):")
        print("   1. Go to Google Drive: https://drive.google.com/drive/folders/" + folder_id)
        print("   2. Select all files (Ctrl+A)")
        print("   3. Right-click → Download (saves as ZIP)")
        print("   4. Extract the ZIP to your Desktop")
        print("   5. Run: python collect_dataset.py --local \"C:/Users/yesam/Desktop/extracted_folder\" --output raw_images")
        print("\n💡 Or try upgrading gdown: pip install --upgrade gdown")
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect GPR images from Google Drive and/or local folders"
    )
    parser.add_argument(
        "--drive",
        type=str,
        help="Google Drive folder URL (e.g., https://drive.google.com/drive/folders/FOLDER_ID)",
    )
    parser.add_argument(
        "--local",
        nargs="+",
        type=Path,
        help="Local folders to scan recursively",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("raw_images"),
        help="Output directory for collected images (default: raw_images/)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only check file counts without copying",
    )

    args = parser.parse_args()

    if not args.drive and not args.local:
        print("❌ Provide at least --drive or --local")
        parser.print_help()
        return

    print("=" * 70)
    print("GPR Dataset Collector")
    print("=" * 70)

    total_collected = 0

    # Collect from Google Drive
    if args.drive:
        print("\n🌐 Google Drive Download")
        print("-" * 70)
        if setup_google_drive_download():
            if not args.verify:
                collected = collect_from_google_drive(args.drive, args.output)
                total_collected += collected
            else:
                print("(verification mode - skipping download)")

    # Collect from local folders
    if args.local:
        print("\n📂 Local Folder Collection")
        print("-" * 70)
        if not args.verify:
            collected = collect_from_local_folders(args.local, args.output)
            total_collected += collected
        else:
            for source_dir in args.local:
                if source_dir.exists():
                    images = list(source_dir.rglob("*"))
                    images = [f for f in images if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
                    print(f"📂 {source_dir}: {len(images)} images")

    print("\n" + "=" * 70)
    print(f"✅ Total collected: {total_collected} images → {args.output}")
    print("=" * 70)

    if total_collected > 0:
        print("\n📋 Next step:")
        print(f"   python visual_classifier.py --show-guide")
        print(f"   python interactive_classifier.py --staging ./staging")


if __name__ == "__main__":
    main()
