"""Leaderboard preprocessing for Image2GPS (Project A)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)
IMAGE_COLUMNS = ["image_path", "filepath", "image", "path", "file_name"]
LAT_COLUMNS = ["Latitude", "latitude", "lat"]
LON_COLUMNS = ["Longitude", "longitude", "lon"]


def _find_column(columns: List[str], aliases: List[str]) -> Optional[str]:
    for alias in aliases:
        if alias in columns:
            return alias
    return None


def _locate_csv(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def resolve_image_path(raw: str, csv_dir: Path) -> Optional[Path]:
    path = Path(raw)
    if path.is_absolute():
        return path if path.exists() else None
    for base in (csv_dir, *csv_dir.parents):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path if path.exists() else None


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def image_to_tensor(img: Image.Image, size: Tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
    img = img.resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous()


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    columns = df.columns.tolist()
    image_col = _find_column(columns, IMAGE_COLUMNS)
    if image_col is None:
        raise KeyError(f"Could not find any of the columns {IMAGE_COLUMNS} in {columns}")
    lat_col = _find_column(columns, LAT_COLUMNS)
    lon_col = _find_column(columns, LON_COLUMNS)

    csv_dir = csv_path.resolve().parent
    images = torch.empty((len(df), 3, *IMAGE_SIZE), dtype=torch.uint8)
    targets = torch.zeros((len(df), 2), dtype=torch.float64)
    failures = 0
    for i, row in enumerate(df.itertuples(index=False)):
        record = row._asdict()
        image_path = resolve_image_path(str(record[image_col]), csv_dir)
        try:
            if image_path is None:
                raise FileNotFoundError(record[image_col])
            images[i] = image_to_tensor(load_image(image_path))
        except Exception as exc:
            failures += 1
            images[i] = 128
            print(f"[preprocess] WARNING: could not load {record[image_col]!r}: {exc}", file=sys.stderr)
        if lat_col and lon_col:
            targets[i, 0] = float(record[lat_col])
            targets[i, 1] = float(record[lon_col])
    if failures:
        print(f"[preprocess] {failures}/{len(df)} images failed to load", file=sys.stderr)
    return images, targets
