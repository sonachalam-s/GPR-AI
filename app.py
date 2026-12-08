"""
GPR B-Scan Image Classifier — Flask Backend
============================================
Loads a PyTorch model (model.pth) and classifies uploaded GPR images into:
    Main classes: metal_rods | metal_pipes | pvc_pipe | chemicals | miscellaneous
    Main classes: metal_rods | metal_pipes | pvc_pipe | chemicals | miscellaneous

Folder layout after saving:
  dataset/metal_rods/
  dataset/metal_pipes/
  dataset/pvc_pipe/
  dataset/chemicals/
    dataset/miscellaneous/
"""

import shutil
import uuid
import logging
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import torch

from gpr_model import (
    MAIN_CLASSES,
    DISPLAY_NAMES,
    IMG_SIZE,
    GPRConvNeXt,
    build_gpr_3ch,
    build_model_from_checkpoint,
)

# ─── Config ───────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
DATASET_DIR= BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "model.pth"

ALLOWED_EXT  = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
CONFIDENCE_THRESHOLD = 60.0
MARGIN_THRESHOLD = 10.0
TTA_PASSES = 1
torch.set_num_threads(1)

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ─── App ──────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB upload limit

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
for cls in MAIN_CLASSES:
    (DATASET_DIR / cls).mkdir(parents=True, exist_ok=True)

# ─── Model definition ─────────────────────────────────────────────────────────

def load_model() -> torch.nn.Module:
    model = GPRConvNeXt(num_classes=len(MAIN_CLASSES), weights=None)
    architecture = "convnext-tiny-random-init"
    if MODEL_PATH.exists():
        try:
            model, architecture = build_model_from_checkpoint(MODEL_PATH, map_location=DEVICE)
            log.info("✅ Loaded model weights from %s (%s)", MODEL_PATH, architecture)
        except Exception as exc:
            log.warning("⚠️  Could not load weights (%s) — using random init.", exc)
    else:
        log.warning("⚠️  model.pth not found at %s — using random init.", MODEL_PATH)

    model.to(DEVICE).eval()
    return model


MODEL = load_model()


def preprocess(image_path: Path) -> torch.Tensor:
    img = Image.open(image_path).convert("L")
    return build_gpr_3ch(img, size=IMG_SIZE).unsqueeze(0).to(DEVICE)


def tta_logits(tensor: torch.Tensor) -> torch.Tensor:
    """Average logits over mild deterministic TTA variants for stability."""
    variants = [
        tensor,
        torch.flip(tensor, dims=[3]),
        torch.roll(tensor, shifts=6, dims=3),
        torch.roll(tensor, shifts=-6, dims=3),
    ]
    variants = variants[:max(1, min(TTA_PASSES, len(variants)))]

    with torch.no_grad():
        logits = []
        for v in variants:
            out = MODEL(v)
            if isinstance(out, tuple):
                out = out[0]
            logits.append(out)
    return torch.stack(logits, dim=0).mean(dim=0)


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict(image_path: Path) -> dict:
    """
    Returns a dict with predicted class, confidence, and full softmax distribution.
    """
    tensor = preprocess(image_path)

    logits = tta_logits(tensor)

    probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    sorted_idx = np.argsort(-probs)
    main_idx = int(sorted_idx[0])
    second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else main_idx
    main_cls = MAIN_CLASSES[main_idx]
    main_conf = float(probs[main_idx]) * 100
    second_conf = float(probs[second_idx]) * 100
    conf_margin = main_conf - second_conf
    uncertain = (main_conf < CONFIDENCE_THRESHOLD) or (conf_margin < MARGIN_THRESHOLD)

    all_main = {MAIN_CLASSES[i]: round(float(probs[i]) * 100, 2)
                for i in range(len(MAIN_CLASSES))}

    return {
        "main_class": main_cls,
        "main_class_display": DISPLAY_NAMES.get(main_cls, main_cls),
        "main_conf": round(main_conf, 2),
        "second_conf": round(second_conf, 2),
        "confidence_margin": round(conf_margin, 2),
        "uncertain": uncertain,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "all_main_probs": all_main,
    }


def save_to_dataset(image_path: Path, result: dict) -> Path:
    """Copy classified image into the appropriate dataset folder."""
    main_cls = result["main_class"]
    dest_dir = DATASET_DIR / main_cls

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / image_path.name
    shutil.copy2(image_path, dest)
    return dest


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        return jsonify({"error": f"Unsupported file type '{suffix}'."}), 400

    # Save upload with a unique name to avoid collisions
    unique_name = f"{uuid.uuid4().hex}{suffix}"
    save_path   = UPLOAD_DIR / unique_name
    file.save(str(save_path))

    try:
        result = predict(save_path)
        if not result.get("uncertain", False):
            save_to_dataset(save_path, result)
    except Exception as exc:
        log.exception("Prediction error")
        return jsonify({"error": str(exc)}), 500

    result["image_url"] = f"/static/uploads/{unique_name}"
    return jsonify(result)


@app.route("/static/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))