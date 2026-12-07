"""Image2GPS leaderboard model (Project A)."""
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

BACKBONE = "convnext_tiny"
NUM_CLUSTERS = 64
GALLERY_SIZE = 2400
KNN_K = 20
KNN_TEMP = 0.03
BLEND_ALPHA = 0.2

ORIGIN_LAT = 39.9519
ORIGIN_LON = -75.1915
COORD_SCALE_M = 100.0
EARTH_RADIUS_M = 6_371_000.0
M_PER_DEG_LAT = EARTH_RADIUS_M * math.pi / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(ORIGIN_LAT))

IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
WEIGHT_FILES = ("model.pt", "model.pth")


def degrees_to_local(latlon: torch.Tensor) -> torch.Tensor:
    latlon = latlon.to(torch.float64)
    east = (latlon[:, 1] - ORIGIN_LON) * M_PER_DEG_LON / COORD_SCALE_M
    north = (latlon[:, 0] - ORIGIN_LAT) * M_PER_DEG_LAT / COORD_SCALE_M
    return torch.stack([east, north], dim=1)


def local_to_degrees(xy: torch.Tensor) -> torch.Tensor:
    xy = xy.to(torch.float64)
    lat = ORIGIN_LAT + xy[:, 1] * COORD_SCALE_M / M_PER_DEG_LAT
    lon = ORIGIN_LON + xy[:, 0] * COORD_SCALE_M / M_PER_DEG_LON
    return torch.stack([lat, lon], dim=1)


def normalize_images(x: torch.Tensor) -> torch.Tensor:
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


def build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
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
        net.classifier[-1] = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone {name!r}")
    return net, dim


class GeoNet(nn.Module):
    def __init__(self, backbone: str = BACKBONE, num_clusters: int = NUM_CLUSTERS,
                 pretrained: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(dim, num_clusters)
        self.reg_head = nn.Linear(dim, 2)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)
        self.register_buffer("centers", torch.zeros(num_clusters, 2))
        self.register_buffer("gallery_feats", torch.zeros(GALLERY_SIZE, dim))
        self.register_buffer("gallery_xy", torch.zeros(GALLERY_SIZE, 2))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state = dict(state_dict)
        for key in ("gallery_feats", "gallery_xy"):
            own = getattr(self, key)
            value = state.get(key, own)
            if value.shape[0] < own.shape[0]:
                value = torch.cat([value, value.new_zeros(own.shape[0] - value.shape[0], *value.shape[1:])])
            state[key] = value
        return super().load_state_dict(state, strict=strict, assign=assign)

    def knn_xy(self, feats: torch.Tensor) -> torch.Tensor | None:
        valid = self.gallery_feats.abs().sum(dim=1) > 0
        if not bool(valid.any()):
            return None
        gal, gal_xy = self.gallery_feats[valid].float(), self.gallery_xy[valid].float()
        sim = F.normalize(feats.float(), dim=1) @ gal.T
        top, idx = sim.topk(min(KNN_K, gal.shape[0]), dim=1)
        w = ((top - top[:, :1]) / KNN_TEMP).softmax(dim=1)
        return (w.unsqueeze(-1) * gal_xy[idx]).sum(dim=1)

    def forward_parts(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.dropout(self.backbone(images))
        logits = self.cls_head(feats)
        probs = logits.float().softmax(dim=1)
        xy = probs @ self.centers.float() + self.reg_head(feats).float()
        return xy, logits

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.forward_parts(images)[0]
        feats = self.backbone(images)
        probs = self.cls_head(feats).float().softmax(dim=1)
        xy = probs @ self.centers.float() + self.reg_head(feats).float()
        knn = self.knn_xy(feats)
        return xy if knn is None else BLEND_ALPHA * xy + (1.0 - BLEND_ALPHA) * knn


def _load_path(path: Any) -> torch.Tensor:
    with Image.open(path) as img:
        img.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
        img = ImageOps.exif_transpose(img).convert("RGB")
    return _pil_to_tensor(img)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous()


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None,
                 device: str | torch.device | None = None) -> None:
        super().__init__()
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = GeoNet(pretrained=False)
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
            return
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
