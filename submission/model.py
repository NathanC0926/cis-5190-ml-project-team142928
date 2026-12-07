"""Image2GPS leaderboard model: MegaLoc place-recognition descriptors + kNN over a geotagged gallery.

MegaLoc (Berton & Masone, 2025, MIT license) = DINOv2 ViT-B/14 backbone + SALAD-style optimal-transport
aggregation, re-implemented here in plain PyTorch. The gallery descriptors and their coordinates are
buffers of the same state_dict, so a single model.pt restores the whole predictor.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

IMAGE_SIZE = (224, 224)
INPUT_SIZE = 322
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
GALLERY_SIZE = 1792
DESC_DIM = 8448
KNN_K = 5
KNN_TEMP = 0.03
BATCH_SIZE = 16
WEIGHT_FILES = ("model.pt", "model.pth")


def normalize_images(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.float().div_(255.0)
    else:
        x = x.float()
        if bool(x.min() < 0.0 or x.max() > 1.0):
            return x
    if tuple(x.shape[-2:]) != IMAGE_SIZE:
        x = F.interpolate(x, size=IMAGE_SIZE, mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _log_otp_solver(log_a, log_b, cost, num_iters: int = 3, reg: float = 1.0) -> torch.Tensor:
    cost = cost / reg
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(cost + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(cost + u.unsqueeze(2), dim=1)
    return cost + u.unsqueeze(2) + v.unsqueeze(1)


def _matching_probs(scores: torch.Tensor, dustbin: torch.Tensor, num_iters: int = 3) -> torch.Tensor:
    b, m, n = scores.shape
    aug = torch.cat([scores, dustbin.to(scores.dtype).expand(b, 1, n)], dim=1)
    norm = -math.log(n + m)
    log_a = torch.full((m + 1,), norm, device=scores.device, dtype=scores.dtype)
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_b = torch.full((n,), norm, device=scores.device, dtype=scores.dtype)
    log_p = _log_otp_solver(log_a.expand(b, -1), log_b.expand(b, -1), aug, num_iters=num_iters)
    return log_p - norm


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(1e-5 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * 4)
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DINOv2(nn.Module):
    def __init__(self, dim: int = 768, depth: int = 12, heads: int = 12, patch: int = 14,
                 pos_grid: int = 37) -> None:
        super().__init__()
        self.patch, self.dim = patch, dim
        self.patch_embed = _PatchEmbed(dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_grid * pos_grid + 1, dim))
        self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def _pos_embed(self, h0: int, w0: int) -> torch.Tensor:
        n = self.pos_embed.shape[1] - 1
        grid = int(math.sqrt(n))
        if h0 == w0 == grid:
            return self.pos_embed
        pos = self.pos_embed.float()
        patch_pos = F.interpolate(pos[:, 1:].reshape(1, grid, grid, self.dim).permute(0, 3, 1, 2),
                                  scale_factor=((w0 + 0.1) / grid, (h0 + 0.1) / grid), mode="bicubic",
                                  antialias=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, self.dim)
        return torch.cat([pos[:, :1], patch_pos], dim=1).to(self.pos_embed.dtype)

    def forward(self, x: torch.Tensor):
        b, _, h, w = x.shape
        h0, w0 = h // self.patch, w // self.patch
        x = torch.cat([self.cls_token.expand(b, -1, -1), self.patch_embed(x)], dim=1)
        x = x + self._pos_embed(h0, w0)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        patches = x[:, 1:].reshape(b, h0, w0, self.dim).permute(0, 3, 1, 2).contiguous()
        return patches, x[:, 0]


class _SaladAggregator(nn.Module):
    def __init__(self, channels: int = 768, clusters: int = 64, cluster_dim: int = 256, token_dim: int = 256,
                 mlp_dim: int = 512) -> None:
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(channels, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, token_dim))
        self.cluster_features = nn.Sequential(nn.Conv2d(channels, mlp_dim, 1), nn.Dropout(0.3), nn.ReLU(),
                                              nn.Conv2d(mlp_dim, cluster_dim, 1))
        self.score = nn.Sequential(nn.Conv2d(channels, mlp_dim, 1), nn.Dropout(0.3), nn.ReLU(),
                                   nn.Conv2d(mlp_dim, clusters, 1))
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, patches: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        f = self.cluster_features(patches).flatten(2)
        p = _matching_probs(self.score(patches).flatten(2), self.dust_bin).exp()[:, :-1, :]
        t = self.token_features(token)
        agg = F.normalize(torch.einsum("bdn,bkn->bdk", f, p), dim=1).flatten(1)
        return F.normalize(torch.cat([F.normalize(t, dim=-1), agg], dim=-1), dim=-1)


class _Aggregator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.agg = _SaladAggregator()
        self.linear = nn.Linear(64 * 256 + 256, DESC_DIM)

    def forward(self, patches: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        return self.linear(self.agg(patches, token))


class RetrievalNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = DINOv2()
        self.aggregator = _Aggregator()
        self.register_buffer("gallery_desc", torch.zeros(GALLERY_SIZE, DESC_DIM, dtype=torch.float16))
        self.register_buffer("gallery_latlon", torch.zeros(GALLERY_SIZE, 2, dtype=torch.float64))
        self.register_buffer("gallery_count", torch.zeros((), dtype=torch.long))

    def describe(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-1] != INPUT_SIZE or images.shape[-2] != INPUT_SIZE:
            images = F.interpolate(images, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False)
        return F.normalize(self.aggregator(*self.backbone(images)).float(), dim=-1)

    def locate(self, desc: torch.Tensor) -> torch.Tensor:
        n = int(self.gallery_count)
        if n == 0:
            return self.gallery_latlon[:1].expand(len(desc), 2).clone()
        sim = desc.float() @ self.gallery_desc[:n].float().T
        top, idx = sim.topk(min(KNN_K, n), dim=1)
        w = ((top - top[:, :1]) / KNN_TEMP).softmax(dim=1).double()
        return (w.unsqueeze(-1) * self.gallery_latlon[:n][idx]).sum(dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.locate(self.describe(images))


def export_state_dict(net: RetrievalNet) -> dict:
    keep_dtype = {"gallery_latlon", "gallery_count"}
    return {k: (v if k in keep_dtype or not v.is_floating_point() else v.half()).detach().cpu().clone()
            for k, v in net.state_dict().items()}


def _load_path(path: Any) -> torch.Tensor:
    with Image.open(path) as img:
        img.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
        img = ImageOps.exif_transpose(img).convert("RGB")
    return _pil_to_tensor(img)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous()


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, device: str | torch.device | None = None) -> None:
        super().__init__()
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RetrievalNet()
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

    @torch.no_grad()
    def forward(self, batch: Any) -> torch.Tensor:
        if isinstance(batch, torch.Tensor) and batch.ndim == 4:
            x = batch
        else:
            x = torch.stack([self._to_tensor(s) for s in batch])
        out = []
        for i in range(0, len(x), BATCH_SIZE):
            out.append(self.model(normalize_images(x[i:i + BATCH_SIZE].to(self.device))).cpu())
        return torch.cat(out).double()

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        return self.forward(batch if isinstance(batch, torch.Tensor) else list(batch)).tolist()


def get_model() -> Model:
    return Model()
