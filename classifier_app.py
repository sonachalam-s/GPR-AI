"""
GPR B-Scan Classifier - Unified Web Interface
Integrates collection, classification, guide, and deployment in one app.
"""

import json
import os
import shutil
import hashlib
from pathlib import Path
from typing import Dict, Tuple

import torch
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64

from gpr_model import build_model_from_checkpoint, build_gpr_3ch

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

# Paths
STAGING_DIR = Path("staging")
DATASET_DIR = Path("dataset")
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
STAGING_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

# Load model
MODEL = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAIN_CLASSES = ["metal_rods", "metal_pipes", "pvc_pipe", "chemicals", "miscellaneous"]
SUB_CLASSES = ["live_wire", "non_live_wire", "void", "water_body", "roots"]

CLASS_INFO = {
    "metal_rods": "Sharp, point-like hyperbola. Very high amplitude, small spread.",
    "metal_pipes": "Wider hyperbola than rods. High amplitude. Larger diameter.",
    "pvc_pipe": "Hyperbolic but lower amplitude than metal. Diffuse boundaries.",
    "chemicals": "Weak signature. Low amplitude. No clear hyperbola.",
    "live_wire": "Sharp linear reflection. Very bright, continuous.",
    "non_live_wire": "Weaker linear reflection. Lower amplitude than live wire.",
    "void": "Polarity inversion. Flat boundary. Dark/light flip.",
    "water_body": "Horizontal layer. Polarity inversion. Signal attenuation below.",
    "roots": "Thin, branching patterns. Low amplitude. Vertical orientation.",
}

CLASSIFICATIONS: Dict[str, str] = {}  # filename -> class_path


def load_classifications():
    """Load existing classifications from progress file."""
    global CLASSIFICATIONS
    progress_file = STAGING_DIR / ".progress.json"
    if progress_file.exists():
        try:
            CLASSIFICATIONS = json.loads(progress_file.read_text())
        except:
            CLASSIFICATIONS = {}


def save_classifications():
    """Save classifications to progress file."""
    progress_file = STAGING_DIR / ".progress.json"
    progress_file.write_text(json.dumps(CLASSIFICATIONS, indent=2))


def load_model():
    """Load GPR classification model."""
    global MODEL
    if MODEL is None:
        try:
            MODEL, arch = build_model_from_checkpoint(Path("model.pth"), torch.device(DEVICE))
            MODEL.to(DEVICE)
            MODEL.eval()
            print(f"✓ Loaded model architecture: {arch}")
        except Exception as e:
            print(f"⚠ Model load failed: {e}. Continuing without inference.")
    return MODEL


def get_class_counts() -> Dict[str, int]:
    """Get count of classified images per class."""
    counts = {}
    for class_path in CLASSIFICATIONS.values():
        counts[class_path] = counts.get(class_path, 0) + 1
    return counts


def get_staging_count() -> int:
    """Count unclassified images in staging."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return len([
        f for f in STAGING_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in image_exts and f.name not in CLASSIFICATIONS
    ])


@app.route("/")
def index():
    """Main UI page."""
    total_staging = get_staging_count() + len(CLASSIFICATIONS)
    return render_template(
        "classifier.html",
        total_images=total_staging,
        classified_count=len(CLASSIFICATIONS),
        class_counts=get_class_counts(),
    )


@app.route("/api/status")
def api_status():
    """Get current status."""
    class_counts = get_class_counts()
    unclassified = get_staging_count()
    total = unclassified + len(CLASSIFICATIONS)
    return jsonify({
        "total": total,
        "classified": len(CLASSIFICATIONS),
        "unclassified": unclassified,
        "by_class": class_counts,
    })


@app.route("/api/next-image")
def api_next_image():
    """Get next unclassified image from staging."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted([
        f for f in STAGING_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in image_exts and f.name not in CLASSIFICATIONS
    ])

    if not images:
        return jsonify({"message": "All images classified!"})

    img_path = images[0]
    try:
        img = Image.open(img_path)
        img.thumbnail((800, 600), Image.Resampling.LANCZOS)
        
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        b64 = base64.b64encode(buffer.getvalue()).decode()

        return jsonify({
            "filename": img_path.name,
            "image": f"data:image/png;base64,{b64}",
            "total": len(CLASSIFICATIONS) + len(images),
            "current": len(CLASSIFICATIONS) + 1,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """Classify an image."""
    data = request.json
    filename = data.get("filename")
    class_path = data.get("class")

    if not filename or not class_path:
        return jsonify({"error": "Missing filename or class"}), 400

    CLASSIFICATIONS[filename] = class_path
    save_classifications()

    return jsonify({
        "success": True,
        "classified_count": len(CLASSIFICATIONS),
        "by_class": get_class_counts(),
    })


@app.route("/api/skip", methods=["POST"])
def api_skip():
    """Skip current image."""
    data = request.json
    filename = data.get("filename")

    if filename and filename in STAGING_DIR.iterdir():
        # Move to skipped folder for later
        skip_dir = STAGING_DIR / "_skipped"
        skip_dir.mkdir(exist_ok=True)
        shutil.move(str(STAGING_DIR / filename), str(skip_dir / filename))

    return jsonify({"success": True})


@app.route("/api/undo", methods=["POST"])
def api_undo():
    """Undo last classification."""
    data = request.json
    filename = data.get("filename")

    if filename and filename in CLASSIFICATIONS:
        del CLASSIFICATIONS[filename]
        save_classifications()

    return jsonify({
        "success": True,
        "classified_count": len(CLASSIFICATIONS),
    })


@app.route("/api/apply-to-dataset", methods=["POST"])
def api_apply_to_dataset():
    """Move classified images to dataset structure."""
    if not CLASSIFICATIONS:
        return jsonify({"error": "No classifications to apply"}), 400

    moved = 0
    skipped = 0

    for filename, class_path in CLASSIFICATIONS.items():
        src = STAGING_DIR / filename

        if not src.exists():
            skipped += 1
            continue

        dest_dir = DATASET_DIR / class_path
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename

        if dest.exists():
            base, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
            counter = 1
            while dest.exists():
                new_name = f"{base}_{counter}.{ext}" if ext else f"{base}_{counter}"
                dest = dest_dir / new_name
                counter += 1

        try:
            shutil.move(str(src), str(dest))
            moved += 1
        except:
            skipped += 1

    CLASSIFICATIONS.clear()
    save_classifications()

    return jsonify({
        "success": True,
        "moved": moved,
        "skipped": skipped,
        "dataset_path": str(DATASET_DIR),
    })


@app.route("/api/guide")
def api_guide():
    """Get classification guide."""
    return jsonify({"classes": CLASS_INFO})


@app.route("/api/upload-batch", methods=["POST"])
def api_upload_batch():
    """Upload images from disk to staging."""
    source_path = request.json.get("source_path")

    if not source_path:
        return jsonify({"error": "No source path provided"}), 400

    source = Path(source_path)
    if not source.exists():
        return jsonify({"error": f"Path not found: {source_path}"}), 400

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in image_exts
    ]

    imported = 0
    for img_path in images:
        dest = STAGING_DIR / img_path.name
        if dest.exists():
            continue
        shutil.copy2(img_path, dest)
        imported += 1

    return jsonify({
        "success": True,
        "imported": imported,
        "total_staging": len([f for f in STAGING_DIR.iterdir() if f.is_file()])
    })


@app.route("/upload/", methods=["POST"])
def upload_file():
    """Handle single file upload."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if file:
        filepath = STAGING_DIR / file.filename
        file.save(filepath)
        return jsonify({"success": True, "filename": file.filename})


if __name__ == "__main__":
    load_classifications()
    try:
        load_model()
    except:
        pass
    app.run(debug=True, host="127.0.0.1", port=5000)
