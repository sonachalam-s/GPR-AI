#!/usr/bin/env python
"""
GPR B-Scan Classifier - Unified Web Interface
Complete one-stop solution for collecting, classifying, and organizing B-scan images
"""

print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║         GPR B-SCAN CLASSIFIER - UNIFIED WEB INTERFACE                    ║
║                 Complete Workflow in One Place                            ║
╚═══════════════════════════════════════════════════════════════════════════╝

FEATURES:
─────────
✓ Professional web interface with real-time image labeling
✓ Drag & drop image upload or browse files
✓ Live progress tracking and class distribution
✓ In-app classification guide (📖 Guide button)
✓ Keyboard shortcuts for fast labeling (1-5, B, S, A, G, Q)
✓ One-click "Apply to Dataset" to organize classified images
✓ Dark theme with cyan accents (system online indicator)

USAGE:
──────
1. Ensure all images are in staging/ directory (or use old script to collect):
   python collect_dataset.py --local "C:/path/to/images" --output raw_images_unique
   python visual_classifier.py --sources raw_images_unique --staging staging

2. Start the web interface:
   python classifier_app.py

3. Open browser and go to:
   http://127.0.0.1:5000

4. Use the interface:
   - Left panel: View B-scan images (upload via drag-drop or browse)
   - Right panel: See classification results and progress
   - Bottom buttons: Select class (1-5) or use keyboard shortcuts
   - Guide button: View detailed class descriptions
   - Apply to Dataset: Move all classified images to dataset/ structure

KEYBOARD SHORTCUTS:
─────────────────
  1-5    Select main class (or sub-class if Miscellaneous)
  B      Back (hide sub-class panel)
  S      Skip current image
  A      Apply all to dataset
  G      Open guide
  Q      Quit (saves progress)

KEYBOARD SHORTCUTS (in GUI):
────────────────────────
  1 = Metal Rods
  2 = Metal Pipes
  3 = PVC Pipe
  4 = Chemicals
  5 = Miscellaneous (then 1-5 for sub-classes)
    1 = Live Wire
    2 = Non-Live Wire
    3 = Void
    4 = Water Body
    5 = Roots

CLASS GUIDE (Quick Reference):
──────────────────────────────
  🔩 METAL_RODS
     → Sharp, point-like hyperbola, very high amplitude

  🔧 METAL_PIPES
     → Wider hyperbola, high amplitude, larger diameter

  🔵 PVC_PIPE
     → Hyperbolic but weaker, more diffuse than metal

  ⚗️  CHEMICALS
     → Weak/irregular reflection, low amplitude

  🔌 MISCELLANEOUS
     - live_wire: bright sharp linear reflection
     - non_live_wire: weaker linear reflection
     - void: polarity inversion, flat boundary
     - water_body: horizontal layer, signal attenuation
     - roots: thin branching, low amplitude

OUTPUT:
───────
  staging/
    - .progress.json (classification history)
    - All original images (unclassified)

  dataset/
    - metal_rods/
    - metal_pipes/
    - pvc_pipe/
    - chemicals/
    - miscellaneous/
      - live_wire/
      - non_live_wire/
      - void/
      - water_body/
      - roots/

REQUIREMENTS:
─────────────
  pip install flask pillow torch torchvision

TIPS:
─────
✓ The web interface saves progress automatically
✓ You can close and resume anytime
✓ Use Apply to Dataset whenever needed (no need to finish all images)
✓ Model predictions (if available) show in the output panel
✓ Keyboard shortcuts work globally (no click needed)

═══════════════════════════════════════════════════════════════════════════
Ready to start? Run:  python classifier_app.py
═══════════════════════════════════════════════════════════════════════════
""")
