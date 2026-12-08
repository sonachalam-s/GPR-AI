"""
Visual GPR Image Classifier
===========================
Collect images from multiple scattered folders and classify them interactively
by viewing their GPR signatures.

Usage:
    python visual_classifier.py --sources "/path/to/google/images" "/path/to/research/images" ...
"""

import argparse
from pathlib import Path
from typing import List

from PIL import Image
import sys


def find_all_images(source_dirs: List[Path]) -> List[Path]:
    """Recursively find all images in source directories."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    all_images = []

    for source_dir in source_dirs:
        if not source_dir.exists():
            print(f"⚠ Source not found: {source_dir}")
            continue

        images = list(source_dir.rglob("*"))
        images = [f for f in images if f.is_file() and f.suffix.lower() in image_exts]
        all_images.extend(images)
        print(f"✅ Found {len(images)} images in {source_dir}")

    return sorted(list(set(all_images)))


def copy_to_staging(images: List[Path], staging_dir: Path) -> int:
    """Copy unique images to staging area for review."""
    import shutil

    staging_dir.mkdir(parents=True, exist_ok=True)
    copied = 0

    for img_path in images:
        dest = staging_dir / img_path.name

        if dest.exists():
            existing_size = dest.stat().st_size
            source_size = img_path.stat().st_size
            if existing_size == source_size:
                continue

        shutil.copy2(img_path, dest)
        copied += 1

    return copied


def print_class_guide() -> None:
    """Print visual guide for GPR classes."""
    guide = """
╔════════════════════════════════════════════════════════════════════════╗
║                       GPR B-SCAN CLASS IDENTIFICATION GUIDE            ║
╚════════════════════════════════════════════════════════════════════════╝

1️⃣  METAL RODS
   ├─ Sharp, well-defined HYPERBOLIC signature (∪ shape)
   ├─ Point reflector (small, localized)
   ├─ High amplitude (bright white)
   ├─ Single sharp peak, minimal spread
   └─ Polarity: Consistent positive or negative

2️⃣  METAL PIPES
   ├─ Hyperbolic signature (∪ shape) but WIDER & MORE DIFFUSE than rods
   ├─ Larger diameter = broader hyperbola
   ├─ High amplitude (bright)
   ├─ Multiple peaks along the hyperbola
   └─ Polarity: Consistent

3️⃣  PVC PIPES
   ├─ Similar hyperbolic shape to metal pipes
   ├─ LOWER amplitude (darker, less bright) than metal
   ├─ Broader, more diffuse hyperbola
   ├─ May show internal reflections
   └─ Polarity: Weaker than metal

4️⃣  NON-METAL OBJECTS (Background/Chemicals)
   ├─ Weak or absent hyperbolic signature
   ├─ Low amplitude (dark, subtle)
   ├─ Irregular, scattered reflections
   ├─ Diffuse patterns
   └─ Polarity: Variable or weak

5️⃣  MISCELLANEOUS SUBTYPES:

   🎯 VOID (Air pocket/empty space)
   ├─ Strong POLARITY INVERSION (black to white or vice versa)
   ├─ Flat horizontal reflection boundary
   ├─ High amplitude NEGATIVE (if surrounding is positive)
   └─ Layer continuity below the void

   🌿 ROOTS
   ├─ Thin, branching linear patterns
   ├─ Low to medium amplitude
   ├─ Vertical to slightly diagonal orientation
   ├─ Multiple thin reflections
   └─ Often clustered or irregular

   💧 WATER BODY
   ├─ Horizontal continuous layer (flat boundary)
   ├─ Medium to high amplitude
   ├─ POLARITY INVERSION above/below interface
   ├─ Smooth, clear layering
   └─ Often blocks signal below (signal attenuation)

   🔌 LIVE WIRE (Metallic cable/conductor)
   ├─ Very sharp, bright LINEAR reflection (not hyperbolic)
   ├─ HIGH amplitude, continuous line
   ├─ Often vertical or at angle
   └─ Very strong signal

   ⚡ NON-LIVE WIRE (Plastic cable/pipe)
   ├─ Weaker LINEAR reflection than live wire
   ├─ Lower amplitude
   ├─ Continuous line but less bright
   └─ May show diffuse boundaries

════════════════════════════════════════════════════════════════════════

QUICK DECISION TREE:
────────────────────

Is it SHARP & HYPERBOLIC (∪ shape)?  
├─ YES → Is it VERY SHARP (small, point-like)?
│  ├─ YES → METAL_RODS
│  └─ NO  → Is amplitude VERY HIGH (bright)?
│     ├─ YES → METAL_PIPES
│     └─ NO  → PVC_PIPE
└─ NO → Go to next question

Is there POLARITY INVERSION (bright ↔ dark flip)?
├─ YES → Is it FLAT HORIZONTAL LAYER?
│  ├─ YES → VOID or WATER_BODY
│  └─ NO  → VOID (likely)
└─ NO → Go to next question

Is it THIN & BRANCHING?
├─ YES → ROOTS

Is it LINEAR & BRIGHT?
├─ YES → LIVE_WIRE
├─ MAYBE (weaker) → NON_LIVE_WIRE

Otherwise → CHEMICALS or MISCELLANEOUS

════════════════════════════════════════════════════════════════════════
"""
    print(guide)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and stage GPR images for classification")
    parser.add_argument("--sources", nargs="+", type=Path, required=True,
                        help="Source directories to search for images")
    parser.add_argument("--staging", type=Path, default=Path("staging"),
                        help="Staging directory to copy images to")
    parser.add_argument("--show-guide", action="store_true",
                        help="Print GPR class identification guide")

    args = parser.parse_args()

    if args.show_guide:
        print_class_guide()
        return

    print("🔍 Scanning source directories...\n")
    all_images = find_all_images(args.sources)

    if not all_images:
        print("❌ No images found in any source directory")
        return

    print(f"\n📊 Total unique images found: {len(all_images)}")

    print(f"\n📋 Copying to staging directory: {args.staging.absolute()}\n")
    copied = copy_to_staging(all_images, args.staging)
    print(f"✅ Copied {copied} images to staging")

    print(f"\n💡 Next step:")
    print(f"   python interactive_classifier.py --staging {args.staging}")


if __name__ == "__main__":
    main()
