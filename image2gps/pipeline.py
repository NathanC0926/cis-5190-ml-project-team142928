"""Dataset pipeline: extract EXIF -> validate & group locations -> leakage-free split.

Usage (from the project root):
    python -m image2gps.pipeline all          # run every stage
    python -m image2gps.pipeline extract      # data/raw/** -> data/interim/raw_metadata.csv
    python -m image2gps.pipeline validate     # -> data/processed/metadata.csv + reports
    python -m image2gps.pipeline split        # -> data/processed/{train,validation,test}.csv
    python -m image2gps.pipeline export-hf    # -> data/hf_dataset/ (Hugging Face imagefolder)

Original images are never modified or deleted.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .exif_gps import ImageReadError, file_sha256, read_image_record
from .geo import Boundary, haversine_m

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
UNSUPPORTED_EXTENSIONS = {".heic", ".heif", ".png", ".dng", ".webp"}
SPLITS = ("train", "validation", "test")
MODEL_COLUMNS = ["image_path", "latitude", "longitude", "location_id", "collector"]


class PipelineError(Exception):
    """Fatal pipeline error (missing input, bad config, empty dataset)."""


@dataclass
class Config:
    root: Path
    group_id: int
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    boundary: Boundary
    boundary_confirmed: bool
    radius_m: float
    time_gap_s: float
    time_link_max_m: float
    split_fractions: Dict[str, float]
    review_min: int
    review_max: int

    @classmethod
    def load(cls, path: Path, root: Path) -> "Config":
        if not path.is_file():
            raise PipelineError(f"Config file not found: {path}")
        try:
            raw = json.loads(path.read_text())
            b = raw["boundary"]
            fractions = {k: float(raw["split"][k]) for k in SPLITS}
            if abs(sum(fractions.values()) - 1.0) > 1e-6 or min(fractions.values()) < 0:
                raise ValueError(f"split fractions must be >= 0 and sum to 1, got {fractions}")
            return cls(
                root=root,
                group_id=int(raw["group_id"]),
                raw_dir=root / raw["raw_dir"],
                interim_dir=root / raw["interim_dir"],
                processed_dir=root / raw["processed_dir"],
                reports_dir=root / raw["reports_dir"],
                boundary=Boundary(b["min_lat"], b["max_lat"], b["min_lon"], b["max_lon"]),
                boundary_confirmed=bool(b.get("confirmed", False)),
                radius_m=float(raw["grouping"]["radius_m"]),
                time_gap_s=float(raw["grouping"]["time_gap_s"]),
                time_link_max_m=float(raw["grouping"]["time_link_max_m"]),
                split_fractions=fractions,
                review_min=int(raw["review"]["min_images"]),
                review_max=int(raw["review"]["max_images"]),
            )
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise PipelineError(f"Invalid config {path}: {exc}") from exc


# --------------------------------------------------------------------------- extract
def extract_records(raw_dir: Path, root: Path) -> pd.DataFrame:
    """Read every file under raw_dir/<collector>/ into one row (errors kept as rows)."""
    if not raw_dir.is_dir():
        raise PipelineError(f"Raw image directory not found: {raw_dir}")
    rows: List[dict] = []
    for collector_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for path in sorted(p for p in collector_dir.rglob("*") if p.is_file()):
            ext = path.suffix.lower()
            if ext not in IMAGE_EXTENSIONS | UNSUPPORTED_EXTENSIONS:
                continue
            row = {
                "image_path": path.relative_to(root).as_posix(),
                "collector": collector_dir.name,
                "file_hash": file_sha256(path),
                "latitude": None, "longitude": None, "timestamp": None,
                "width": 0, "height": 0, "format": None, "orientation": None,
                "read_error": None,
            }
            if ext in UNSUPPORTED_EXTENSIONS:
                row["read_error"] = f"unsupported format {ext} (export as JPEG / 'Most Compatible')"
            else:
                try:
                    row.update(read_image_record(path))
                except ImageReadError as exc:
                    row["read_error"] = str(exc)
            rows.append(row)
    if not rows:
        raise PipelineError(f"No images found under {raw_dir}/<collector_name>/")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- validate
def validate_records(df: pd.DataFrame, boundary: Boundary) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split records into (clean, rejected). Rejected has a `reason` column."""
    reasons: List[Optional[str]] = []
    seen_hashes: Dict[str, str] = {}
    for row in df.itertuples(index=False):
        reason = None
        if isinstance(row.read_error, str) and row.read_error:
            reason = f"unreadable: {row.read_error}"
        elif not row.width or not row.height:
            reason = "zero width or height"
        elif row.latitude is None or row.longitude is None or pd.isna(row.latitude) or pd.isna(row.longitude):
            reason = "missing GPS"
        elif not boundary.contains(float(row.latitude), float(row.longitude)):
            reason = f"outside boundary ({row.latitude:.6f}, {row.longitude:.6f})"
        elif row.file_hash in seen_hashes:
            reason = f"duplicate of {seen_hashes[row.file_hash]}"
        if reason is None:
            seen_hashes[row.file_hash] = row.image_path
        reasons.append(reason)
    out = df.copy()
    out["reason"] = reasons
    clean = out[out["reason"].isna()].drop(columns=["reason", "read_error"]).reset_index(drop=True)
    rejected = out[out["reason"].notna()].reset_index(drop=True)
    clean["latitude"] = clean["latitude"].astype(float)
    clean["longitude"] = clean["longitude"].astype(float)
    return clean, rejected


def _seconds(ts: Optional[str]) -> Optional[float]:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return None


def group_locations(df: pd.DataFrame, radius_m: float, time_gap_s: float = 0.0,
                    time_link_max_m: float = 0.0) -> pd.DataFrame:
    """Assign a deterministic `location_id` to every image.

    An image joins (1) the previous image's group if the same collector shot it within
    `time_gap_s` seconds and it is within `time_link_max_m` of that group's center
    (keeps one 8-photo burst together despite GPS jitter); otherwise (2) the nearest
    existing group whose center is within `radius_m`; otherwise (3) a new group.
    Group centers are the running mean of member coordinates.
    """
    if df.empty:
        return df.assign(location_id=pd.Series(dtype=str))
    order = df.assign(_ts=df["timestamp"].map(_seconds))
    order = order.assign(_ts_sort=order["_ts"].fillna(np.inf))
    order = order.sort_values(["collector", "_ts_sort", "image_path"], kind="mergesort")

    sums: List[List[float]] = []  # [sum_lat, sum_lon, count]
    assignment: Dict[int, int] = {}
    prev_idx = prev_group = None
    for idx, row in order.iterrows():
        lat, lon = float(row["latitude"]), float(row["longitude"])
        group = None
        if prev_idx is not None and time_gap_s > 0:
            prev = order.loc[prev_idx]
            if (prev["collector"] == row["collector"] and row["_ts"] is not None
                    and prev["_ts"] is not None and not pd.isna(row["_ts"]) and not pd.isna(prev["_ts"])
                    and 0 <= row["_ts"] - prev["_ts"] <= time_gap_s):
                s = sums[prev_group]
                if haversine_m(lat, lon, s[0] / s[2], s[1] / s[2]) <= time_link_max_m:
                    group = prev_group
        if group is None:
            best = None
            for g, s in enumerate(sums):
                d = haversine_m(lat, lon, s[0] / s[2], s[1] / s[2])
                if d <= radius_m and (best is None or d < best[0]):
                    best = (d, g)
            group = best[1] if best else None
        if group is None:
            sums.append([0.0, 0.0, 0])
            group = len(sums) - 1
        sums[group][0] += lat
        sums[group][1] += lon
        sums[group][2] += 1
        assignment[idx] = group
        prev_idx, prev_group = idx, group

    out = df.copy()
    out["location_id"] = [f"loc_{assignment[i] + 1:04d}" for i in df.index]
    return out


def location_summary(df: pd.DataFrame, review_min: int, review_max: int) -> pd.DataFrame:
    summary = (
        df.groupby("location_id")
        .agg(num_images=("image_path", "size"), latitude=("latitude", "mean"),
             longitude=("longitude", "mean"), collector=("collector", lambda c: ",".join(sorted(set(c)))))
        .reset_index()
    )
    spread = []
    for loc, grp in df.groupby("location_id"):
        c_lat, c_lon = grp["latitude"].mean(), grp["longitude"].mean()
        spread.append(max(haversine_m(a, b, c_lat, c_lon) for a, b in zip(grp["latitude"], grp["longitude"])))
    summary["max_spread_m"] = spread
    summary["flag"] = np.where(summary["num_images"] < review_min, "too_few",
                               np.where(summary["num_images"] > review_max, "too_many", ""))
    return summary


# --------------------------------------------------------------------------- split
def split_locations(location_ids, seed: int, fractions: Dict[str, float]) -> Dict[str, str]:
    """Deterministically assign whole locations to train/validation/test."""
    locs = sorted(set(location_ids))
    n = len(locs)
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(n * fractions["test"]))
    n_val = int(round(n * fractions["validation"]))
    if n >= 3:  # guarantee every split is non-empty when possible
        n_test = max(n_test, 1 if fractions["test"] > 0 else 0)
        n_val = max(n_val, 1 if fractions["validation"] > 0 else 0)
    mapping = {}
    for rank, i in enumerate(perm):
        mapping[locs[i]] = "test" if rank < n_test else "validation" if rank < n_test + n_val else "train"
    return mapping


def check_leakage(splits: Dict[str, pd.DataFrame]) -> None:
    for column in ("location_id", "file_hash"):
        owner: Dict[str, str] = {}
        for name, frame in splits.items():
            for value in frame[column].unique():
                if value in owner and owner[value] != name:
                    raise PipelineError(f"Leakage: {column}={value} in both {owner[value]} and {name}")
                owner[value] = name


# --------------------------------------------------------------------------- stages
def stage_extract(cfg: Config) -> pd.DataFrame:
    df = extract_records(cfg.raw_dir, cfg.root)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.interim_dir / "raw_metadata.csv", index=False)
    print(f"[extract] {len(df)} files from {df['collector'].nunique()} collector(s)")
    return df


def stage_validate(cfg: Config) -> pd.DataFrame:
    raw_csv = cfg.interim_dir / "raw_metadata.csv"
    if not raw_csv.is_file():
        raise PipelineError(f"{raw_csv} not found; run the 'extract' stage first")
    if not cfg.boundary_confirmed:
        print("[validate] WARNING: boundary in configs/dataset.json is not confirmed yet", file=sys.stderr)
    raw = pd.read_csv(raw_csv, dtype={"read_error": object, "timestamp": object})
    clean, rejected = validate_records(raw, cfg.boundary)
    if clean.empty:
        raise PipelineError("No valid images after validation; see data/reports/rejected_images.csv")
    clean = group_locations(clean, cfg.radius_m, cfg.time_gap_s, cfg.time_link_max_m)
    summary = location_summary(clean, cfg.review_min, cfg.review_max)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(cfg.processed_dir / "metadata.csv", index=False)
    rejected[["image_path", "collector", "reason"]].to_csv(cfg.reports_dir / "rejected_images.csv", index=False)
    summary.to_csv(cfg.reports_dir / "location_summary.csv", index=False)
    flagged = int((summary["flag"] != "").sum())
    print(f"[validate] {len(clean)} valid, {len(rejected)} rejected, "
          f"{len(summary)} locations ({flagged} flagged for review)")
    return clean


def stage_split(cfg: Config) -> Dict[str, pd.DataFrame]:
    meta_csv = cfg.processed_dir / "metadata.csv"
    if not meta_csv.is_file():
        raise PipelineError(f"{meta_csv} not found; run the 'validate' stage first")
    meta = pd.read_csv(meta_csv)
    if meta.empty:
        raise PipelineError("metadata.csv is empty")
    mapping = split_locations(meta["location_id"], cfg.group_id, cfg.split_fractions)
    meta["split"] = meta["location_id"].map(mapping)
    splits = {name: meta[meta["split"] == name].sort_values("image_path").reset_index(drop=True)
              for name in SPLITS}
    check_leakage(splits)
    for name, frame in splits.items():
        frame[MODEL_COLUMNS].to_csv(cfg.processed_dir / f"{name}.csv", index=False)

    stats = {
        "group_id": cfg.group_id,
        "boundary_confirmed": cfg.boundary_confirmed,
        "num_images": int(len(meta)),
        "num_locations": int(meta["location_id"].nunique()),
        "collectors": {k: int(v) for k, v in meta["collector"].value_counts().sort_index().items()},
        "splits": {n: {"images": int(len(f)), "locations": int(f["location_id"].nunique())}
                   for n, f in splits.items()},
        "latitude": {"mean": float(meta["latitude"].mean()), "std": float(meta["latitude"].std(ddof=0))},
        "longitude": {"mean": float(meta["longitude"].mean()), "std": float(meta["longitude"].std(ddof=0))},
        "acceptance": {"min_images_480": bool(len(meta) >= 480),
                       "min_locations_60": bool(meta["location_id"].nunique() >= 60)},
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "dataset_summary.json").write_text(json.dumps(stats, indent=2))
    print("[split] " + ", ".join(f"{n}: {s['images']} imgs / {s['locations']} locs"
                                 for n, s in stats["splits"].items()))
    return splits


def stage_export_hf(cfg: Config, out_dir: Path) -> None:
    """Copy accepted images into a Hugging Face `imagefolder` layout with metadata.csv per split."""
    for name in SPLITS:
        split_csv = cfg.processed_dir / f"{name}.csv"
        if not split_csv.is_file():
            raise PipelineError(f"{split_csv} not found; run the 'split' stage first")
        frame = pd.read_csv(split_csv)
        dest = out_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        names = []
        for row in frame.itertuples(index=False):
            src = cfg.root / row.image_path
            file_name = f"{row.collector}_{Path(row.image_path).name}"
            shutil.copy2(src, dest / file_name)
            names.append(file_name)
        out = frame.drop(columns=["image_path"]).assign(file_name=names)
        out[["file_name", "latitude", "longitude", "location_id", "collector"]].to_csv(
            dest / "metadata.csv", index=False)
        print(f"[export-hf] {name}: {len(out)} images -> {dest}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["extract", "validate", "split", "all", "export-hf"])
    parser.add_argument("--config", default="configs/dataset.json")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--hf-out", default="data/hf_dataset")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        cfg = Config.load(root / args.config, root)
        if args.stage in ("extract", "all"):
            stage_extract(cfg)
        if args.stage in ("validate", "all"):
            stage_validate(cfg)
        if args.stage in ("split", "all"):
            stage_split(cfg)
        if args.stage == "export-hf":
            stage_export_hf(cfg, root / args.hf_out)
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
