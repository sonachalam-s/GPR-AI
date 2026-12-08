"""Shared model and preprocessing utilities for GPR B-scan classification."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image, ImageFilter, ImageOps

MAIN_CLASSES = ["metal_rods", "metal_pipes", "pvc_pipe", "chemicals", "miscellaneous"]
DISPLAY_NAMES: Dict[str, str] = {
    "metal_rods": "Metal Rods",
    "metal_pipes": "Metal Pipes",
    "pvc_pipe": "PVC Pipes",
    "chemicals": "Non-Metal Objects",
    "miscellaneous": "Miscellaneous / Background",
}

IMG_SIZE = 224


class GPRConvNeXt(nn.Module):
    """ConvNeXt-Tiny classifier tuned for small GPR image datasets."""

    def __init__(self, num_classes: int = 5, weights: str | None = "DEFAULT"):
        super().__init__()
        if weights == "DEFAULT":
            backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        else:
            backbone = models.convnext_tiny(weights=None)

        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Linear(in_features, num_classes)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class LegacyGPRResNet(nn.Module):
    """Legacy two-head ResNet-18 kept for backward compatibility with old checkpoints."""

    def __init__(self, num_main: int = 5, num_sub: int = 5):
        super().__init__()
        backbone = models.resnet18(weights=None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head_main = nn.Linear(in_features, num_main)
        self.head_sub = nn.Linear(in_features, num_sub)

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        return self.head_main(feat), self.head_sub(feat)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _robust_normalize(gray: np.ndarray) -> np.ndarray:
    low, high = np.percentile(gray, [1.0, 99.0])
    if high <= low:
        return np.clip(gray, 0.0, 1.0)
    return np.clip((gray - low) / (high - low), 0.0, 1.0)


def _gradient_channel(arr: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(arr)
    mag = np.sqrt(gx * gx + gy * gy)
    max_val = float(np.max(mag))
    if max_val > 1e-8:
        mag = mag / max_val
    return np.clip(mag, 0.0, 1.0)


def build_gpr_3ch(image: Image.Image, size: int = IMG_SIZE) -> torch.Tensor:
    """Build a 3-channel tensor: normalized raw, contrast-enhanced, gradient."""
    gray = image.convert("L").resize((size, size), Image.BILINEAR)

    raw = np.asarray(gray, dtype=np.float32) / 255.0
    raw = _robust_normalize(raw)

    enhanced_pil = ImageOps.equalize(gray)
    enhanced = np.asarray(enhanced_pil, dtype=np.float32) / 255.0
    enhanced = _robust_normalize(enhanced)

    grad = _gradient_channel(raw)

    arr = np.stack([raw, enhanced, grad], axis=0)
    tensor = torch.from_numpy(arr).float()

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def physics_aware_augment(tensor: torch.Tensor, p_noise: float = 0.6) -> torch.Tensor:
    """Apply mild augmentations that preserve GPR geometry semantics."""
    x = tensor.clone()

    if random.random() < 0.5:
        x = torch.flip(x, dims=[2])

    if random.random() < 0.5:
        shift_x = random.randint(-10, 10)
        shift_y = random.randint(-4, 4)
        x = torch.roll(x, shifts=(shift_y, shift_x), dims=(1, 2))

    if random.random() < 0.4:
        amp_scale = random.uniform(0.9, 1.1)
        x = x * amp_scale

    if random.random() < p_noise:
        noise = torch.randn_like(x) * random.uniform(0.005, 0.03)
        x = x + noise

    if random.random() < 0.3:
        pil = _tensor_to_pil_approx(x)
        pil = pil.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.0)))
        x = build_gpr_3ch(pil, size=x.shape[-1])

    return x


def _tensor_to_pil_approx(tensor: torch.Tensor) -> Image.Image:
    """Convert normalized tensor back to grayscale PIL for blur augmentation."""
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    x = tensor * std + mean
    x = torch.clamp(x, 0.0, 1.0)
    gray = x.mean(dim=0).cpu().numpy()
    gray = (gray * 255.0).astype(np.uint8)
    return Image.fromarray(gray, mode="L")


def save_checkpoint(model: nn.Module, out_path: Path, best_score: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "classes": MAIN_CLASSES,
            "img_size": IMG_SIZE,
            "best_macro_f1": float(best_score),
            "architecture": "convnext_tiny",
        },
        out_path,
    )


def load_model_weights(model: nn.Module, model_path: Path, map_location: torch.device) -> Tuple[bool, str]:
    if not model_path.exists():
        return False, f"model file not found at {model_path}"

    state = torch.load(model_path, map_location=map_location)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    model.load_state_dict(state)
    return True, "weights loaded"


def build_model_from_checkpoint(model_path: Path, map_location: torch.device) -> Tuple[nn.Module, str]:
    """Load either new ConvNeXt checkpoints or legacy two-head ResNet checkpoints."""
    state = torch.load(model_path, map_location=map_location)
    if isinstance(state, dict) and "model" in state:
        state_dict = state["model"]
    else:
        state_dict = state

    keys = list(state_dict.keys())
    if any(k.startswith("head_main.") for k in keys):
        model = LegacyGPRResNet(num_main=len(MAIN_CLASSES), num_sub=5)
        model.load_state_dict(state_dict)
        return model, "legacy-resnet18-two-head"

    model = GPRConvNeXt(num_classes=len(MAIN_CLASSES), weights=None)
    model.load_state_dict(state_dict)
    return model, "convnext-tiny"
