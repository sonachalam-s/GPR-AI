"""
═══════════════════════════════════════════════════════════════════════════════
                    GPR B-SCAN AUTOMATED CLASSIFICATION SYSTEM
═══════════════════════════════════════════════════════════════════════════════

A complete end-to-end solution for organizing, classifying, and training a deep 
learning model on Ground Penetrating Radar (GPR) B-scan images.

Current Status:
✅ Training pipeline: ConvNeXt-Tiny with transfer learning
✅ Inference + REST API: Flask web interface with real-time classification  
✅ Evaluation metrics: Accuracy, F1, calibration, confusion matrix
✅ Confidence gating: Low-confidence rejection for field safety
✅ Test-time augmentation: More stable predictions

═══════════════════════════════════════════════════════════════════════════════
QUICK START
═══════════════════════════════════════════════════════════════════════════════

Run this first to see complete instructions:

    python QUICK_START.py

This will print a step-by-step guide to:
  1. Download images from Google Drive
  2. Collect from local folders
  3. Classify them interactively
  4. Train the model
  5. Start the web app


═══════════════════════════════════════════════════════════════════════════════
FILE REFERENCE
═══════════════════════════════════════════════════════════════════════════════

📊 DATASET ORGANIZATION:
  collect_dataset.py           - Download from Google Drive & collect from folders
  visual_classifier.py         - Print classification guide
  interactive_classifier.py    - Visually classify images one-by-one
  apply_classifications.py     - Move classified images to dataset/
  organize_images.py           - Auto-organize by filename patterns (legacy)

🧠 MODEL TRAINING & INFERENCE:
  gpr_model.py                 - Shared ConvNeXt & preprocessing utilities
  train_model.py               - Transfer learning training pipeline
  evaluate_model.py            - Compute metrics (F1, calibration, etc)
  app.py                        - Flask REST API with web UI
  model.pth                     - Trained model weights

🎨 WEB INTERFACE:
  templates/index.html         - Interactive web UI for classification
  static/uploads/              - Uploaded image storage

⚙️ CONFIGURATION:
  requirements.txt             - Python dependencies
  QUICK_START.py              - This quick start guide


═══════════════════════════════════════════════════════════════════════════════
COMPLETE WORKFLOW
═══════════════════════════════════════════════════════════════════════════════

1. COLLECT IMAGES FROM GOOGLE DRIVE / LOCAL FOLDERS
   ──────────────────────────────────────────────────

   python collect_dataset.py --drive "https://drive.google.com/drive/folders/YOUR_ID" \\
                             --local "C:/path/to/local" \\
                             --output raw_images

   Creates: raw_images/ with all your GPR scans


2. UNDERSTAND GPR CLASSES
   ──────────────────────

   python visual_classifier.py --show-guide

   Learn to identify:
   ✓ Metal Rods    - sharp, point-like hyperbolas
   ✓ Metal Pipes   - wider hyperbolas, high amplitude
   ✓ PVC Pipes     - hyperbolic but lower amplitude
   ✓ Non-Metal     - weak, diffuse reflections
   ✓ Voids         - polarity inversion, flat boundary
   ✓ Roots         - thin, branching patterns
   ✓ Water Bodies  - horizontal layers, signal attenuation
   ✓ Live Wires    - sharp linear reflections
   ✓ Non-Live      - weaker linear reflections


3. CLASSIFY IMAGES INTERACTIVELY
   ─────────────────────────────

   python interactive_classifier.py --staging ./staging

   - Shows each image in visual GUI
   - Click buttons to classify
   - Progress auto-saves
   - Use Back to reconsider, Skip to defer

   Creates: staging/.progress.json with classifications


4. APPLY TO DATASET STRUCTURE
   ──────────────────────────

   python apply_classifications.py --staging ./staging --dataset ./dataset

   Organizes into:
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


5. TRAIN THE MODEL
   ───────────────

   python train_model.py

   Trains ConvNeXt-Tiny via:
   - Stage A: Freeze backbone, train classifier head (~6 epochs)
   - Stage B: Unfreeze & fine-tune all layers (~34 epochs)
   - Early stopping on validation macro-F1
   - Class-weighted loss for imbalanced data
   - Outputs: model.pth


6. EVALUATE MODEL PERFORMANCE
   ──────────────────────────

   python evaluate_model.py

   Reports:
   ✓ Top-1 Accuracy
   ✓ Macro Precision / Recall / F1
   ✓ Per-class metrics
   ✓ Confusion matrix
   ✓ Calibration (Brier score, ECE)


7. START WEB APP
   ────────────

   python app.py

   Opens http://localhost:5000
   Upload B-scans → Get predictions with confidence
   Uncertain predictions shown to user for review


═══════════════════════════════════════════════════════════════════════════════
INSTALLATION & SETUP
═══════════════════════════════════════════════════════════════════════════════

Virtual Environment (Recommended):
──────────────────────────────────

  python -m venv .venv
  .venv\\Scripts\\activate

  pip install -r requirements.txt
  pip install gdown  # For Google Drive download


Running Scripts:
────────────────

With virtual environment activated:

  python collect_dataset.py ...
  python interactive_classifier.py ...
  python train_model.py
  python app.py


═══════════════════════════════════════════════════════════════════════════════
KEY FEATURES
═══════════════════════════════════════════════════════════════════════════════

✅ GPR-Specific Preprocessing
   - 3-channel input: raw, contrast-enhanced, gradient
   - Robust normalization for varying scan conditions
   - Physics-aware augmentation (no vertical flips, sensible rotations)

✅ Transfer Learning
   - ConvNeXt-Tiny backbone (ImageNet pretrained)
   - Two-stage fine-tuning for small datasets
   - Class-weighted loss for imbalanced data

✅ Deployment Safety
   - Test-time augmentation for stability
   - Confidence thresholds + top-2 margin gating
   - Uncertain predictions withheld from auto-save
   - Low-confidence warning in UI

✅ Evaluation
   - Macro-F1 (primary metric for imbalanced data)
   - Confusion matrix, per-class metrics
   - Calibration: Expected Calibration Error, Brier score
   - Handles sparse class distribution

✅ Extensibility
   - Modular design: gpr_model.py shared by train/eval/app
   - Legacy checkpoint compatibility (old ResNet models still work)
   - Easy to swap architectures or loss functions


═══════════════════════════════════════════════════════════════════════════════
DATASET REQUIREMENTS
═══════════════════════════════════════════════════════════════════════════════

Minimum:
  - ~20 images total to start training

Recommended:
  - 4000+ images for robust model (your target)
  - Balanced across classes or use class weighting
  - Diverse conditions: different sensors, depths, soil types

Image Format:
  - JPG, PNG, BMP, TIFF (grayscale or color, auto-converted to grayscale)
  - Any resolution (auto-resized to 224x224)


═══════════════════════════════════════════════════════════════════════════════
CONFIGURATION / HYPERPARAMETERS
═══════════════════════════════════════════════════════════════════════════════

Training (train_model.py):
  BATCH_SIZE = 16
  HEAD_EPOCHS = 6           # Warmup phase
  FINETUNE_EPOCHS = 34      # Full fine-tune phase
  HEAD_LR = 1e-4
  FULL_LR = 2e-5
  PATIENCE = 10             # Early stopping patience
  Label smoothing = 0.05

Inference (app.py):
  CONFIDENCE_THRESHOLD = 60.0    # Min confidence to auto-save
  MARGIN_THRESHOLD = 10.0        # Min margin between top-2 classes
  TTA_PASSES = 4                 # Test-time augmentation variants


═══════════════════════════════════════════════════════════════════════════════
TROUBLESHOOTING
═══════════════════════════════════════════════════════════════════════════════

❌ "torch not found"
   → pip install torch torchvision

❌ "gdown installation failed"
   → Try: pip install --upgrade gdown
   → Or manually download from Drive and use --local option

❌ "No images found"
   → Check file extensions are .jpg/.png/.bmp/.tif
   → Verify folder paths are correct
   → Run: python collect_dataset.py --local "PATH" --verify

❌ "GUI not showing (text mode only)"
   → pip install pillow
   → Restart: python interactive_classifier.py

❌ "Model training too slow"
   → Reduce BATCH_SIZE to fit in GPU memory
   → Set NUM_WORKERS to 0 if on Windows
   → Disable TTA in app.py if needed (change TTA_PASSES = 1)

❌ "Low accuracy after training"
   → Ensure classes are well-separated in your dataset
   → Check if images are properly classified
   → Try more epochs (increase FINETUNE_EPOCHS)
   → Use different split strategy (stratified split is default)


═══════════════════════════════════════════════════════════════════════════════
NEXT STEPS
═══════════════════════════════════════════════════════════════════════════════

1. Get your Google Drive folder link
2. Run: python QUICK_START.py
3. Follow the printed instructions step-by-step
4. Share images with the team via: python app.py


═══════════════════════════════════════════════════════════════════════════════
"""

if __name__ == "__main__":
    print(__doc__)
