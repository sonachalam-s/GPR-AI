"""
Quick Start: Complete Image Collection & Classification Workflow
=================================================================

This guide walks you through collecting images from Google Drive and classifying them.
"""

GUIDE = """
╔═══════════════════════════════════════════════════════════════════════════╗
║           GPR DATASET ORGANIZATION - COMPLETE QUICK START                 ║
╚═══════════════════════════════════════════════════════════════════════════╝

Your images are on Google Drive and scattered across folders. Here's the complete
3-step process to organize everything:

════════════════════════════════════════════════════════════════════════════════
STEP 0: Get Your Google Drive Folder Link
════════════════════════════════════════════════════════════════════════════════

1. Open Google Drive and go to your GPR images folder
2. Right-click the folder → "Get link"
3. Copy the link (looks like: https://drive.google.com/drive/folders/FOLDER_ID)
4. Make sure it's set to "Anyone with the link can view" or public


════════════════════════════════════════════════════════════════════════════════
STEP 1: Install Required Package
════════════════════════════════════════════════════════════════════════════════

Open PowerShell and run:

    pip install gdown

(This allows downloading from Google Drive. If this fails, use manual download
below instead.)


════════════════════════════════════════════════════════════════════════════════
STEP 2: Collect All Images
════════════════════════════════════════════════════════════════════════════════

OPTION A: From Google Drive (Automatic)
─────────────────────────────────────────

    python collect_dataset.py --drive "https://drive.google.com/drive/folders/YOUR_FOLDER_ID" --output raw_images

Replace YOUR_FOLDER_ID with your actual folder ID from the link.

Example:
    python collect_dataset.py --drive "https://drive.google.com/drive/folders/1a2B3c4D5e6F7g8H9i0J" --output raw_images


OPTION B: From Local Desktop & Folders (Manual Download)
─────────────────────────────────────────────────────────

If Google Drive download doesn't work:
  1. Download the folders from Drive manually
  2. Save them to your Desktop or Documents
  3. Run:

    python collect_dataset.py --local "C:/Users/YourName/Desktop/gpr_folder1" "D:/Research/gpr_data" --output raw_images

Replace paths with your actual locations.


OPTION C: Both Google Drive + Local Folders
────────────────────────────────────────────

    python collect_dataset.py --drive "LINK" --local "PATH1" "PATH2" --output raw_images


════════════════════════════════════════════════════════════════════════════════
STEP 3: Review Classification Guide
════════════════════════════════════════════════════════════════════════════════

Before classifying, understand what you're looking for:

    python visual_classifier.py --show-guide

This prints helpful descriptions of each class with visual characteristics.


════════════════════════════════════════════════════════════════════════════════
STEP 4: Classify Images Interactively
════════════════════════════════════════════════════════════════════════════════

    python interactive_classifier.py --staging ./staging

This will:
  ✓ Show each image one by one
  ✓ Let you click to select the correct class
  ✓ Save your progress automatically
  ✓ Handle miscellaneous sub-types (void, roots, water, wires)

Controls:
  ⬅ Back               → Go to previous image
  Skip                 → Skip this one, classify later  
  Save & Quit ✓        → Finish and save


════════════════════════════════════════════════════════════════════════════════
STEP 5: Apply Classifications to Dataset
════════════════════════════════════════════════════════════════════════════════

    python apply_classifications.py --staging ./staging --dataset ./dataset

This moves all classified images to the final folder structure:

    dataset/
    ├── metal_rods/
    ├── metal_pipes/
    ├── pvc_pipe/
    ├── chemicals/
    └── miscellaneous/
        ├── void/
        ├── roots/
        ├── water_body/
        ├── live_wire/
        └── non_live_wire/


════════════════════════════════════════════════════════════════════════════════
STEP 6: Train Your Model
════════════════════════════════════════════════════════════════════════════════

    python train_model.py

This trains the ConvNeXt model with your organized dataset.

Note: You need at least 20 images total for training to start.


════════════════════════════════════════════════════════════════════════════════
COMPLETE COMMAND SEQUENCE (Copy & Paste)
════════════════════════════════════════════════════════════════════════════════

For PowerShell on Windows:

# Step 0: Install gdown
pip install gdown

# Step 1: Download from Google Drive
python collect_dataset.py --drive "PASTE_YOUR_FOLDER_LINK_HERE" --output raw_images

# Step 2: Show classification guide
python visual_classifier.py --show-guide

# Step 3: Classify interactively
python interactive_classifier.py --staging ./staging

# Step 4: Apply to dataset
python apply_classifications.py --staging ./staging --dataset ./dataset

# Step 5: Train model
python train_model.py

# Step 6: Evaluate
python evaluate_model.py

# Step 7: Start web app
python app.py


════════════════════════════════════════════════════════════════════════════════
TROUBLESHOOTING
════════════════════════════════════════════════════════════════════════════════

❌ "gdown not found"
   → Run: pip install gdown --upgrade

❌ "Permission denied" on Google Drive download
   → Make sure folder link is shared/public
   → Try manually downloading and using --local option instead

❌ No images found in raw_images/
   → Check folder paths are correct
   → Make sure images have .jpg, .png, .tif, .bmp extensions (case-insensitive)

❌ GUI not showing (only text mode)
   → Run: pip install pillow
   → Then restart: python interactive_classifier.py

❌ Empty staging folder after classification
   → Check if .progress.json exists in staging/
   → Verify you classified at least one image

════════════════════════════════════════════════════════════════════════════════
TIPS FOR FASTER CLASSIFICATION
════════════════════════════════════════════════════════════════════════════════

✓ Do a quick scan first with visual_classifier.py --show-guide to memorize classes
✓ Use keyboard shortcuts in GUI: Back/Skip buttons are fast  
✓ Focus on main classes first, then go back for uncertain ones
✓ The system auto-saves, so you can pause anytime and resume later
✓ If image quality is poor, skip it and manually organize later

════════════════════════════════════════════════════════════════════════════════
"""


if __name__ == "__main__":
    print(GUIDE)
