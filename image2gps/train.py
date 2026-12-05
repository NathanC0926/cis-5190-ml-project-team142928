"""Train the Image2GPS model defined in submission/model.py.

Example (from the project root):
    python -m image2gps.train --epochs 25
    python -m image2gps.train --train-csv data/processed/train.csv starter/train/metadata.csv

The best checkpoint (lowest validation mean distance) is written to submission/model.pt,
ready for starter/eval_project_a.py and the leaderboard.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from submission import model as M  # noqa: E402
from submission import preprocess as P  # noqa: E402


# --------------------------------------------------------------------------- data
def read_labeled_csv(csv_path: Path) -> Tuple[List[Path], np.ndarray]:
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    img_col = P._find_column(cols, P.IMAGE_COLUMNS)
    lat_col = P._find_column(cols, P.LAT_COLUMNS)
    lon_col = P._find_column(cols, P.LON_COLUMNS)
    if not (img_col and lat_col and lon_col):
        raise KeyError(f"{csv_path} needs image/latitude/longitude columns, has {cols}")
    csv_dir = csv_path.resolve().parent
    paths, coords, missing = [], [], 0
    for raw, lat, lon in zip(df[img_col], df[lat_col], df[lon_col]):
        path = P.resolve_image_path(str(raw), csv_dir)
        if path is None:
            missing += 1
            continue
        paths.append(path)
        coords.append((float(lat), float(lon)))
    if missing:
        print(f"[data] WARNING: {missing} images listed in {csv_path} were not found and are skipped")
    return paths, np.asarray(coords, dtype=np.float64).reshape(-1, 2)


def load_cached(path: Path, size: int) -> np.ndarray:
    img = P.load_image(path).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8).copy()


class CachedImageDataset(Dataset):
    """Decodes every training image once (upright, squashed to size x size) and keeps it in RAM."""

    def __init__(self, paths: List[Path], latlon: np.ndarray, transform, cache_size: int = 256) -> None:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            self.images = list(pool.map(lambda p: load_cached(p, cache_size), paths))
        self.targets = M.degrees_to_local(torch.from_numpy(latlon)).float()
        self.transform = transform
        print(f"[data] cached {len(self.images)} training images in {time.time() - t0:.1f}s")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.transform(Image.fromarray(self.images[idx])), self.targets[idx]


def train_transform() -> T.Compose:
    """Augmentations aimed at the robustness shifts the test set may contain:
    lighting/weather (color jitter, grayscale, blur), framing (crop/scale, small tilt,
    perspective) and occluders such as people (random erasing). No horizontal flip:
    a mirrored scene is a view that does not exist on campus."""
    return T.Compose([
        T.RandomResizedCrop(M.IMAGE_SIZE, scale=(0.55, 1.0), ratio=(0.75, 1.33)),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.35, 0.04)], p=0.8),
        T.RandomGrayscale(p=0.05),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        T.RandomApply([T.RandomRotation(6)], p=0.3),
        T.RandomPerspective(distortion_scale=0.15, p=0.2),
        T.ToTensor(),
        T.Normalize(M.IMAGE_MEAN, M.IMAGE_STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


# --------------------------------------------------------------------------- metrics
def haversine_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * M.EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


@torch.no_grad()
def evaluate(net: M.GeoNet, images_u8: torch.Tensor, latlon: np.ndarray, device, batch_size: int = 64) -> dict:
    net.eval()
    preds = []
    for i in range(0, len(images_u8), batch_size):
        x = M.normalize_images(images_u8[i:i + batch_size].to(device))
        preds.append(M.local_to_degrees(net(x)).cpu().numpy())
    pred = np.concatenate(preds)
    dist = haversine_np(pred, latlon)
    return {"mean_m": float(dist.mean()), "median_m": float(np.median(dist)),
            "p90_m": float(np.percentile(dist, 90))}


# --------------------------------------------------------------------------- training
def init_centers(net: M.GeoNet, latlon: np.ndarray, seed: int) -> None:
    xy = M.degrees_to_local(torch.from_numpy(latlon)).numpy()
    unique = np.unique(np.round(xy, 4), axis=0)
    k = min(net.centers.shape[0], len(unique))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(unique)
    centers = km.cluster_centers_
    if k < net.centers.shape[0]:  # too few distinct places: repeat anchors (harmless for the softmax mix)
        centers = np.resize(centers, (net.centers.shape[0], 2))
    net.centers.copy_(torch.from_numpy(centers).float())
    print(f"[model] {k} distinct anchor locations from {len(unique)} unique GPS points")


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-csv", nargs="+", default=["data/processed/train.csv"])
    p.add_argument("--val-csv", default="data/processed/validation.csv")
    p.add_argument("--output", default="submission/model.pt")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of the heads")
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--cls-weight", type=float, default=0.3, help="weight of the anchor cross-entropy")
    p.add_argument("--cache-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    p.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    p.add_argument("--seed", type=int, default=142928)
    p.add_argument("--log-dir", default="runs")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device()
    print(f"[setup] device={device} backbone={M.BACKBONE} clusters={M.NUM_CLUSTERS}")

    paths, latlon = [], []
    for csv in args.train_csv:
        p_, c_ = read_labeled_csv(PROJECT_ROOT / csv if not Path(csv).is_absolute() else Path(csv))
        paths += p_
        latlon.append(c_)
    latlon = np.concatenate(latlon)
    if len(paths) == 0:
        raise SystemExit("No training images found")
    val_csv = PROJECT_ROOT / args.val_csv if not Path(args.val_csv).is_absolute() else Path(args.val_csv)
    val_images, val_y = P.prepare_data(str(val_csv))  # exactly the leaderboard preprocessing
    val_latlon = val_y.numpy()

    train_ds = CachedImageDataset(paths, latlon, train_transform(), args.cache_size)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=len(train_ds) > args.batch_size,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)

    net = M.GeoNet(pretrained=not args.no_pretrained)
    init_centers(net, latlon, args.seed)
    net.to(device)

    head_params = list(net.cls_head.parameters()) + list(net.reg_head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": net.backbone.parameters(), "lr": args.backbone_lr},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loader))
    warmup = int(args.warmup_epochs * len(loader))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mean_pred = np.repeat(latlon.mean(axis=0, keepdims=True), len(val_latlon), axis=0)
    baseline_mean = float(haversine_np(mean_pred, val_latlon).mean())
    print(f"[eval] predict-the-train-mean baseline on validation: {baseline_mean:.2f} m")

    output = PROJECT_ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, run_loss, run_dist, n = time.time(), 0.0, 0.0, 0
        for images, target in loader:
            images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                xy, logits = net.forward_parts(images)
            dist = torch.sqrt(((xy - target) ** 2).sum(dim=1) + 1e-8)  # model units (1 = 100 m)
            nearest = torch.cdist(target, net.centers.float()).argmin(dim=1)
            ce = F.cross_entropy(logits.float(), nearest, label_smoothing=0.1)
            loss = dist.mean() + args.cls_weight * ce
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item() * len(images)
            run_dist += dist.sum().item() * M.COORD_SCALE_M
            n += len(images)

        metrics = evaluate(net, val_images, val_latlon, device)
        record = {"epoch": epoch, "train_loss": run_loss / n, "train_dist_m": run_dist / n, **metrics,
                  "seconds": time.time() - t0}
        history.append(record)
        improved = metrics["mean_m"] < best
        if improved:
            best = metrics["mean_m"]
            torch.save(net.state_dict(), output)
        print(f"epoch {epoch:3d}/{args.epochs} loss {record['train_loss']:.4f} "
              f"train {record['train_dist_m']:.1f} m | val mean {metrics['mean_m']:.1f} m "
              f"median {metrics['median_m']:.1f} m p90 {metrics['p90_m']:.1f} m "
              f"({record['seconds']:.0f}s){'  *saved' if improved else ''}")

    log_dir = PROJECT_ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{time.strftime('%Y%m%d_%H%M%S')}.json"
    log_path.write_text(json.dumps({"args": vars(args), "backbone": M.BACKBONE, "baseline_mean_m": baseline_mean,
                                    "best_val_mean_m": best, "history": history}, indent=2))
    print(f"[done] best validation mean distance {best:.2f} m -> {output}  (log: {log_path})")


if __name__ == "__main__":
    main()
