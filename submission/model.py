"""Image2GPS leaderboard model (Project A).

Architecture
    ImageNet-pretrained CNN backbone -> pooled features -> two heads:
      * classification over K "anchor" locations (k-means centers of the training GPS points)
      * a small 2-D regression residual
    prediction = sum_k softmax(logits)_k * center_k + residual
in a local metric frame (east/north meters around a fixed campus origin, scaled by 100 m).
Training minimizes the predicted-to-true distance directly (the leaderboard metric)
plus an auxiliary cross-entropy on the nearest anchor.

Everything needed for inference is either hard-coded below (origin, scale, image stats)
or saved in the state_dict (backbone/heads + the `centers` buffer), so the grader can
load model.pt into `Model().model` and call predict().
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models

# ---- architecture (must match the checkpoint) --------------------------------------
BACKBONE = "convnext_tiny"  # one of: resnet18, resnet50, efficientnet_b0, convnext_tiny
NUM_CLUSTERS = 32

# ---- hard-coded coordinate frame -----------------------------------------------------
ORIGIN_LAT = 39.9519  # roughly the center of the 33rd/34th/Walnut/Spruce block
ORIGIN_LON = -75.1915
COORD_SCALE_M = 100.0  # 1.0 model unit == 100 m
EARTH_RADIUS_M = 6_371_000.0
M_PER_DEG_LAT = EARTH_RADIUS_M * math.pi / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(ORIGIN_LAT))

IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
WEIGHT_FILES = ("model.pt", "model.pth")


# ---- coordinate helpers ---------------------------------------------------------------
def degrees_to_local(latlon: torch.Tensor) -> torch.Tensor:
    """[N, 2] (lat, lon) degrees -> [N, 2] (east, north) in model units. Uses float64 math."""
    latlon = latlon.to(torch.float64)
    east = (latlon[:, 1] - ORIGIN_LON) * M_PER_DEG_LON / COORD_SCALE_M
    north = (latlon[:, 0] - ORIGIN_LAT) * M_PER_DEG_LAT / COORD_SCALE_M
    return torch.stack([east, north], dim=1)


def local_to_degrees(xy: torch.Tensor) -> torch.Tensor:
    """[N, 2] (east, north) model units -> [N, 2] (lat, lon) degrees in float64."""
    xy = xy.to(torch.float64)
    lat = ORIGIN_LAT + xy[:, 1] * COORD_SCALE_M / M_PER_DEG_LAT
    lon = ORIGIN_LON + xy[:, 0] * COORD_SCALE_M / M_PER_DEG_LON
    return torch.stack([lat, lon], dim=1)


def normalize_images(x: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] or float [0,1] images -> ImageNet-normalized float32 at 224x224.

    Float input outside [0, 1] is assumed to be normalized already.
    """
    if x.dtype == torch.uint8:
        x = x.float().div_(255.0)
        already_normalized = False
    else:
        x = x.float()
        already_normalized = bool(x.min() < 0.0 or x.max() > 1.0)
    if tuple(x.shape[-2:]) != IMAGE_SIZE:
        x = F.interpolate(x, size=IMAGE_SIZE, mode="bilinear", align_corners=False, antialias=True)
    if already_normalized:
        return x
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ---- network --------------------------------------------------------------------------
def build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Return (feature extractor producing [N, D], D)."""
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    elif name == "convnext_tiny":
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        dim = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()  # keeps LayerNorm2d + Flatten
    else:
        raise ValueError(f"Unknown backbone {name!r}")
    return net, dim


class GeoNet(nn.Module):
    """Backbone + anchor-classification head + residual head. Works in model units."""

    def __init__(self, backbone: str = BACKBONE, num_clusters: int = NUM_CLUSTERS,
                 pretrained: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(dim, num_clusters)
        self.reg_head = nn.Linear(dim, 2)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)
        # Anchor locations in model units; filled by train.py (k-means) and saved in model.pt.
        self.register_buffer("centers", torch.zeros(num_clusters, 2))

    def forward_parts(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """images: ImageNet-normalized float [N,3,224,224] -> (xy [N,2], logits [N,K])."""
        feats = self.dropout(self.backbone(images))
        logits = self.cls_head(feats)
        probs = logits.float().softmax(dim=1)
        xy = probs @ self.centers.float() + self.reg_head(feats).float()
        return xy, logits

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_parts(images)[0]


# ---- leaderboard wrapper ---------------------------------------------------------------
def _load_path(path: Any) -> torch.Tensor:
    with Image.open(path) as img:
        img.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
        img = ImageOps.exif_transpose(img).convert("RGB")
    return _pil_to_tensor(img)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous()


class Model(nn.Module):
    """Instantiable with no arguments; `predict(batch)` returns [[lat, lon], ...] in degrees."""

    def __init__(self, weights_path: str | Path | None = None,
                 device: str | torch.device | None = None) -> None:
        super().__init__()
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = GeoNet(pretrained=False)  # weights come from model.pt, never downloaded
        self._load_weights(weights_path)
        self.model.to(self.device)
        self.model.eval()

    def _load_weights(self, weights_path: str | Path | None) -> None:
        if weights_path is not None:
            candidates = [Path(weights_path)]
        else:
            here = Path(__file__).resolve().parent
            candidates = [here / name for name in WEIGHT_FILES]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return  # the grader loads model.pt itself after construction
        checkpoint = torch.load(path, map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)

    def _to_tensor(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        if isinstance(sample, np.ndarray):
            t = torch.from_numpy(sample)
            return t.permute(2, 0, 1) if t.ndim == 3 and t.shape[-1] == 3 else t
        if isinstance(sample, (str, Path)):
            return _load_path(sample)
        if isinstance(sample, Image.Image):
            return _pil_to_tensor(sample)
        if isinstance(sample, dict):
            for key in ("image", "input", "pixel_values"):
                if key in sample:
                    return self._to_tensor(sample[key])
        if isinstance(sample, Sequence) and len(sample) > 0:
            return self._to_tensor(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    def forward(self, batch: Any) -> torch.Tensor:
        """Batch (tensor [N,3,H,W] or iterable of samples) -> [N, 2] float64 (lat, lon)."""
        if isinstance(batch, torch.Tensor) and batch.ndim == 4:
            x = batch
        else:
            x = torch.stack([self._to_tensor(s) for s in batch])
        x = normalize_images(x.to(self.device))
        with torch.no_grad():
            xy = self.model(x)
        return local_to_degrees(xy).cpu()

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        return self.forward(list(batch) if not isinstance(batch, torch.Tensor) else batch).tolist()


def get_model() -> Model:
    return Model()
