"""
Quick Start Guide for Image Organization
=========================================

Your images are scattered across different folders and need to be organized
into the dataset structure. Here's a 3-step process:

STEP 1: Print the Classification Guide
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run this to understand what each class looks like:

    python visual_classifier.py --show-guide

Review the guide carefully. It explains:
  - Sharp hyperbolic signatures → Metal Rods
  - Wider hyperbolas → Metal Pipes or PVC Pipes
  - Polarity inversion → Voids or Water Bodies
  - Thin branching → Roots
  - Sharp linear → Live Wires
  - And more...


STEP 2: Collect & Stage Your Images
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


Run this to find all your images from scattered folders:

    python visual_classifier.py --sources "C:/path/to/google/images" "C:/path/to/research/images" ...

This will:
  1. Scan both folders recursively
  2. Find all unique images
  3. Copy them to a "staging" folder for review


Common examples:
  - One folder from Google:
    python visual_classifier.py --sources "C:/Downloads/GPR_images"

  - Multiple folders:
    python visual_classifier.py --sources "C:/Downloads/google" "D:/Research/college/gpr_data"

  - From USB or network:
    python visual_classifier.py --sources "F:/dataset1" "F:/dataset2"


STEP 3: Classify Images Interactively
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run the visual classifier:

    python interactive_classifier.py --staging ./staging

This will:
  1. Show each image one by one
  2. Display helpful hints based on filename
  3. Let you click buttons to classify:
     - Green buttons: Main classes (metal_rods, metal_pipes, etc.)
     - Orange buttons: Sub-classes (void, roots, water_body, etc.)
  4. Save progress as you go (you can resume if interrupted)

Controls:
  ⬅ Back    → Go to previous image
  Skip      → Skip current image (classify later)
  Save & Quit ✓ → Save progress and close


STEP 4: Apply Classifications to Dataset
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run this to move classified images to the final folder structure:

    python apply_classifications.py --staging ./staging --dataset ./dataset

This will:
  1. Create the proper folder structure
  2. Move images from staging to their class folders
  3. Avoid overwriting duplicates


════════════════════════════════════════════════════════════════════════════════

COMPLETE EXAMPLE (Copy & Paste if on Windows PowerShell):

# Step 1: Show guide
python visual_classifier.py --show-guide

# Step 2: Collect images from your folders
# (Update paths to your actual image folders)
python visual_classifier.py --sources "D:/my_gpr_images" "C:/Users/Downloads/gpr_dataset"

# Step 3: Classify them visually
python interactive_classifier.py

# Step 4: Apply to dataset
python apply_classifications.py

════════════════════════════════════════════════════════════════════════════════

TIPS:

✓ You can run steps multiple times:
  - Step 1: Always review the guide if unsure
  - Step 2: Add more image sources if you find new folders later
  - Step 3: Run visual classifier again to refine classifications
  - Step 4: Only run once staging is complete

✓ The system saves progress:
  - Your classifications are saved in staging/.progress.json
  - If you close the classifier, just run it again to resume

✓ Questions during classification?
  - Use the "Back" button to reconsider
  - Use "Skip" to defer decision, classify later
  - Re-read the guide if unsure about a class

════════════════════════════════════════════════════════════════════════════════
"""


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--show":
        print(__doc__)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
