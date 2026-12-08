"""
Main hyperbola detector for GPR B-scan images.

Pipeline:
1) Detect bright hyperbola-like candidates
2) Score and select the most relevant hyperbola
3) Return tight bounding box
4) Classify as Metal (0) or Non-metal (1)
5) Print human-readable and YOLO outputs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import torch
except Exception:
    torch = None


MODEL_CLASS_HINT = {
    "metal_rods": "metal",
    "metal_pipes": "metal",
    "pvc_pipe": "non-metal",
    "chemicals": "non-metal",
    "miscellaneous": "non-metal",
}


@dataclass
class Candidate:
    bbox: Tuple[int, int, int, int]
    relevance: float
    brightness: float
    contrast: float
    symmetry: float
    completeness: float
    apex_sharpness: float
    reason: str


@dataclass
class ClassificationResult:
    class_id: int
    class_name: str
    confidence: float
    uncertainty: str
    explanation: str


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def load_grayscale(path: Path) -> np.ndarray:
    """Load image as normalized float grayscale in range [0, 1]."""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # Contrast stretch for robust thresholding across different scan styles.
    lo = float(np.percentile(arr, 2))
    hi = float(np.percentile(arr, 98))
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    return np.clip(arr, 0.0, 1.0)


def smooth_image(img: np.ndarray, radius: float = 1.4) -> np.ndarray:
    pil = Image.fromarray((img * 255.0).astype(np.uint8), mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(pil, dtype=np.float32) / 255.0


def connected_components(binary: np.ndarray, min_pixels: int) -> List[np.ndarray]:
    """Return connected components as arrays of (y, x) coordinates."""
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    components: List[np.ndarray] = []

    ys, xs = np.where(binary)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue

        stack = [(y0, x0)]
        visited[y0, x0] = True
        pts: List[Tuple[int, int]] = []

        while stack:
            y, x = stack.pop()
            pts.append((y, x))

            for ny in (y - 1, y, y + 1):
                if ny < 0 or ny >= h:
                    continue
                for nx in (x - 1, x, x + 1):
                    if nx < 0 or nx >= w:
                        continue
                    if visited[ny, nx] or not binary[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        if len(pts) >= min_pixels:
            components.append(np.asarray(pts, dtype=np.int32))

    return components


def _row_spans(points: np.ndarray) -> Dict[int, Tuple[int, int]]:
    """Map row y -> (min_x, max_x) for a component."""
    spans: Dict[int, Tuple[int, int]] = {}
    for y, x in points.tolist():
        if y not in spans:
            spans[y] = (x, x)
        else:
            lo, hi = spans[y]
            spans[y] = (min(lo, x), max(hi, x))
    return spans


def score_candidate(
    points: np.ndarray,
    img: np.ndarray,
    h: int,
    w: int,
) -> Optional[Candidate]:
    ys = points[:, 0]
    xs = points[:, 1]

    y_min = int(ys.min())
    y_max = int(ys.max())
    x_min = int(xs.min())
    x_max = int(xs.max())

    bw = x_max - x_min + 1
    bh = y_max - y_min + 1
    area = int(points.shape[0])

    # Basic geometric filtering.
    if bw < 10 or bh < 8:
        return None
    if bh > int(0.75 * h):
        return None

    # Tight bounding box within image coordinates.
    bbox = (max(0, x_min), max(0, y_min), min(w - 1, x_max), min(h - 1, y_max))

    # Apex estimation: top row pixels and intensity-weighted x.
    top_row_mask = ys == y_min
    top_xs = xs[top_row_mask]
    if top_xs.size == 0:
        return None
    top_intensities = img[y_min, top_xs]
    if np.sum(top_intensities) > 1e-6:
        apex_x = float(np.sum(top_xs * top_intensities) / np.sum(top_intensities))
    else:
        apex_x = float(np.mean(top_xs))

    spans = _row_spans(points)
    candidate_rows = [y for y in range(y_min, y_max + 1) if y in spans]
    if len(candidate_rows) < 6:
        return None

    widths: List[float] = []
    center_devs: List[float] = []
    valid_rows = 0

    for y in candidate_rows:
        lo, hi = spans[y]
        width = float(hi - lo + 1)
        center = (lo + hi) * 0.5

        # Enforce branch presence around apex x for hyperbola-like shape.
        if lo < apex_x < hi and width >= 4.0:
            widths.append(width)
            center_devs.append(abs(center - apex_x) / max(width * 0.5, 1.0))
            valid_rows += 1

    completeness = valid_rows / max(len(candidate_rows), 1)
    if valid_rows < 5 or completeness < 0.35:
        return None

    # Hyperbola cue: width should generally increase downward from apex.
    widths_arr = np.asarray(widths, dtype=np.float32)
    if widths_arr.size < 4:
        return None
    diffs = np.diff(widths_arr)
    widening = float(np.mean(diffs >= -1.0))

    symmetry = 1.0 - float(np.mean(center_devs))
    symmetry = _clamp01(symmetry)

    component_values = img[ys, xs]
    brightness = float(np.mean(component_values))

    # Local contrast from ring around bbox.
    margin = max(4, int(0.08 * max(bw, bh)))
    rx0 = max(0, x_min - margin)
    ry0 = max(0, y_min - margin)
    rx1 = min(w - 1, x_max + margin)
    ry1 = min(h - 1, y_max + margin)

    ring = img[ry0:ry1 + 1, rx0:rx1 + 1]
    inner = img[y_min:y_max + 1, x_min:x_max + 1]
    ring_sum = float(np.sum(ring))
    inner_sum = float(np.sum(inner))
    ring_count = ring.size
    inner_count = inner.size

    if ring_count > inner_count:
        background_mean = (ring_sum - inner_sum) / max(ring_count - inner_count, 1)
    else:
        background_mean = float(np.mean(ring))
    contrast = _clamp01(brightness - background_mean)

    # Apex sharpness: apex row intensity relative to immediate local neighborhood.
    apex_y = y_min
    ax = int(round(apex_x))
    ay0 = max(0, apex_y - 2)
    ay1 = min(h - 1, apex_y + 2)
    ax0 = max(0, ax - 2)
    ax1 = min(w - 1, ax + 2)
    local_patch = img[ay0:ay1 + 1, ax0:ax1 + 1]
    apex_value = float(img[apex_y, min(max(ax, 0), w - 1)])
    apex_sharpness = _clamp01(apex_value - float(np.mean(local_patch)))

    shape_score = 0.45 * symmetry + 0.35 * completeness + 0.20 * widening
    relevance = (
        0.34 * brightness
        + 0.24 * contrast
        + 0.24 * shape_score
        + 0.18 * apex_sharpness
    )
    relevance = _clamp01(relevance)

    reason = (
        f"brightness={brightness:.3f}, contrast={contrast:.3f}, "
        f"symmetry={symmetry:.3f}, completeness={completeness:.3f}"
    )
    return Candidate(
        bbox=bbox,
        relevance=relevance,
        brightness=brightness,
        contrast=contrast,
        symmetry=symmetry,
        completeness=completeness,
        apex_sharpness=apex_sharpness,
        reason=reason,
    )


def detect_hyperbolas(img: np.ndarray) -> List[Candidate]:
    h, w = img.shape
    smooth = smooth_image(img)

    # Keep strongest reflections and exclude very top band where direct wave noise is common.
    threshold = float(np.percentile(smooth, 92.0))
    binary = smooth >= threshold
    top_ignore = max(2, int(0.03 * h))
    binary[:top_ignore, :] = False

    min_pixels = max(35, int(0.00035 * h * w))
    components = connected_components(binary, min_pixels=min_pixels)

    candidates: List[Candidate] = []
    for comp in components:
        candidate = score_candidate(comp, smooth, h=h, w=w)
        if candidate is not None:
            candidates.append(candidate)

    candidates.sort(key=lambda c: c.relevance, reverse=True)
    return candidates


def _expand_bbox(
    bbox: Tuple[int, int, int, int],
    image_w: int,
    image_h: int,
    pad_ratio: float = 0.20,
) -> Tuple[int, int, int, int]:
    x_min, y_min, x_max, y_max = bbox
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1
    px = max(2, int(bw * pad_ratio))
    py = max(2, int(bh * pad_ratio))
    return (
        max(0, x_min - px),
        max(0, y_min - py),
        min(image_w - 1, x_max + px),
        min(image_h - 1, y_max + py),
    )


def _crop_pil(image_path: Path, bbox: Tuple[int, int, int, int]) -> Image.Image:
    img = Image.open(image_path).convert("L")
    x_min, y_min, x_max, y_max = bbox
    return img.crop((x_min, y_min, x_max + 1, y_max + 1))


def _load_optional_model(model_path: Path, device: str):
    """Load trained classifier if available; return None if unavailable."""
    if torch is None or not model_path.exists():
        return None

    try:
        from gpr_model import build_gpr_3ch, build_model_from_checkpoint, MAIN_CLASSES

        model, arch = build_model_from_checkpoint(model_path, map_location=torch.device(device))
        model.to(device)
        model.eval()
        return {
            "model": model,
            "arch": arch,
            "classes": MAIN_CLASSES,
            "build_gpr_3ch": build_gpr_3ch,
            "device": device,
        }
    except Exception:
        return None


def _classify_crop_with_model(
    model_ctx,
    crop_img: Image.Image,
    full_img: Image.Image,
) -> Optional[Dict[str, float]]:
    """Infer metal probability from crop and full image; returns None on failure."""
    if model_ctx is None or torch is None:
        return None

    model = model_ctx["model"]
    classes = model_ctx["classes"]
    device = model_ctx["device"]
    build_gpr_3ch = model_ctx["build_gpr_3ch"]

    try:
        with torch.no_grad():
            crop_tensor = build_gpr_3ch(crop_img).unsqueeze(0).to(device)
            full_tensor = build_gpr_3ch(full_img).unsqueeze(0).to(device)

            crop_logits = model(crop_tensor)
            full_logits = model(full_tensor)
            if isinstance(crop_logits, tuple):
                crop_logits = crop_logits[0]
            if isinstance(full_logits, tuple):
                full_logits = full_logits[0]

            crop_probs = torch.softmax(crop_logits, dim=1).squeeze(0).cpu().numpy()
            full_probs = torch.softmax(full_logits, dim=1).squeeze(0).cpu().numpy()

        crop_metal = 0.0
        full_metal = 0.0
        for idx, cls in enumerate(classes):
            hint = MODEL_CLASS_HINT.get(cls, "non-metal")
            if hint == "metal":
                crop_metal += float(crop_probs[idx])
                full_metal += float(full_probs[idx])

        model_metal_prob = 0.70 * crop_metal + 0.30 * full_metal
        top_idx = int(np.argmax(crop_probs))
        top_class = classes[top_idx]
        top_prob = float(crop_probs[top_idx])
        return {
            "model_metal_prob": _clamp01(model_metal_prob),
            "crop_top_class": top_class,
            "crop_top_prob": _clamp01(top_prob),
            "crop_metal_prob": _clamp01(crop_metal),
            "full_metal_prob": _clamp01(full_metal),
        }
    except Exception:
        return None


def classify_material(
    candidate: Candidate,
    image_path: Path,
    image_w: int,
    image_h: int,
    model_ctx=None,
) -> ClassificationResult:
    """Hybrid material classification: heuristic + optional trained model."""
    metal_evidence = (
        0.38 * candidate.brightness
        + 0.30 * candidate.contrast
        + 0.20 * candidate.apex_sharpness
        + 0.12 * candidate.symmetry
    )
    heuristic_prob = _clamp01((metal_evidence - 0.22) / 0.78)

    model_extra = None
    try:
        full_img = Image.open(image_path).convert("L")
        exp_bbox = _expand_bbox(candidate.bbox, image_w=image_w, image_h=image_h)
        crop_img = _crop_pil(image_path, exp_bbox)
        model_extra = _classify_crop_with_model(model_ctx, crop_img=crop_img, full_img=full_img)
    except Exception:
        model_extra = None

    if model_extra is not None:
        final_metal_prob = 0.60 * model_extra["model_metal_prob"] + 0.40 * heuristic_prob
        model_note = (
            f"model-assisted (crop_top={model_extra['crop_top_class']}, "
            f"crop_top_prob={model_extra['crop_top_prob']:.3f}, "
            f"metal_prob={model_extra['model_metal_prob']:.3f})"
        )
    else:
        final_metal_prob = heuristic_prob
        model_note = "heuristic-only (model unavailable)"

    metal = final_metal_prob >= 0.50 and candidate.contrast >= 0.04
    class_id = 0 if metal else 1
    class_name = "Metal" if metal else "Non-metal"

    margin = abs(final_metal_prob - 0.50) / 0.50
    confidence = _clamp01(0.60 * candidate.relevance + 0.40 * _clamp01(margin))

    uncertainty_items: List[str] = []
    if candidate.completeness < 0.55:
        uncertainty_items.append("shape is partially incomplete")
    if candidate.symmetry < 0.55:
        uncertainty_items.append("limited left-right symmetry")
    if candidate.contrast < 0.08:
        uncertainty_items.append("low local contrast")

    if uncertainty_items:
        uncertainty = "Uncertainty: " + "; ".join(uncertainty_items) + "."
    else:
        uncertainty = "Uncertainty: low."

    explanation = (
        f"heuristic_metal_prob={heuristic_prob:.3f}, "
        f"final_metal_prob={final_metal_prob:.3f}, {model_note}"
    )
    return ClassificationResult(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        uncertainty=uncertainty,
        explanation=explanation,
    )


def to_yolo(
    bbox: Tuple[int, int, int, int],
    class_id: int,
    image_w: int,
    image_h: int,
) -> str:
    x_min, y_min, x_max, y_max = bbox
    x_center = ((x_min + x_max) * 0.5) / image_w
    y_center = ((y_min + y_max) * 0.5) / image_h
    width = (x_max - x_min) / image_w
    height = (y_max - y_min) / image_h
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def save_annotated_image(
    image_path: Path,
    bbox: Tuple[int, int, int, int],
    label: str,
    output_path: Path,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    x_min, y_min, x_max, y_max = bbox
    draw.rectangle([x_min, y_min, x_max, y_max], outline=(0, 255, 255), width=2)
    draw.text((x_min, max(0, y_min - 14)), label, fill=(0, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def predict_main_hyperbola(
    image_path: Path,
    model_path: Optional[Path] = None,
    disable_model: bool = False,
) -> Optional[Dict[str, object]]:
    """Return structured prediction for the main hyperbola or None if not found."""
    img = load_grayscale(image_path)
    h, w = img.shape

    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    if disable_model:
        model_ctx = None
    else:
        model_ctx = _load_optional_model(model_path or Path("model.pth"), device=device)

    candidates = detect_hyperbolas(img)
    if not candidates:
        return None

    best = candidates[0]
    cls = classify_material(
        best,
        image_path=image_path,
        image_w=w,
        image_h=h,
        model_ctx=model_ctx,
    )
    yolo_line = to_yolo(best.bbox, cls.class_id, image_w=w, image_h=h)

    return {
        "bbox": best.bbox,
        "class_id": cls.class_id,
        "class_name": cls.class_name,
        "confidence": cls.confidence,
        "candidate_reason": best.reason,
        "decision_reason": cls.explanation,
        "uncertainty": cls.uncertainty,
        "yolo": yolo_line,
    }


def run_pipeline(
    image_path: Path,
    save_annotated: Optional[Path] = None,
    model_path: Optional[Path] = None,
    disable_model: bool = False,
) -> int:
    pred = predict_main_hyperbola(
        image_path,
        model_path=model_path,
        disable_model=disable_model,
    )
    if pred is None:
        print("No valid hyperbola detected")
        return 1

    bbox = pred["bbox"]
    class_name = str(pred["class_name"])
    confidence = float(pred["confidence"])
    candidate_reason = str(pred["candidate_reason"])
    decision_reason = str(pred["decision_reason"])
    uncertainty = str(pred["uncertainty"])
    yolo_line = str(pred["yolo"])

    print("Bounding Box: " + str(bbox))
    print()
    print(f"Material Classification: {class_name}")
    print()
    print(f"Confidence Score: {confidence:.3f}")
    print()
    print("Explanation:")
    print("- Selected highest-scoring hyperbola candidate in the full image")
    print(f"- Key features: {candidate_reason}")
    print(f"- Decision features: {decision_reason}")
    print(f"- {uncertainty}")
    print()
    print("YOLO Training Output:")
    print(yolo_line)

    if save_annotated is not None:
        label = f"{class_name} ({confidence:.2f})"
        save_annotated_image(image_path, bbox, label=label, output_path=save_annotated)

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and classify the main hyperbola in a GPR B-scan image."
    )
    parser.add_argument("image", type=Path, help="Path to input GPR B-scan image")
    parser.add_argument(
        "--save-annotated",
        type=Path,
        default=None,
        help="Optional path to save image with selected bounding box",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model.pth"),
        help="Classifier checkpoint for model-assisted material decision",
    )
    parser.add_argument(
        "--disable-model",
        action="store_true",
        help="Disable model-assisted classification and use heuristics only",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.image.exists():
        raise SystemExit(f"Input image not found: {args.image}")

    raise SystemExit(
        run_pipeline(
            args.image,
            save_annotated=args.save_annotated,
            model_path=args.model_path,
            disable_model=args.disable_model,
        )
    )
