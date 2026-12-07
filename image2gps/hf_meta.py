"""Build raw/metadata.csv and README.md for the Hugging Face dataset repo -> data/hf_meta/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hf_meta"

CARD = """---
license: cc-by-4.0
task_categories:
- image-feature-extraction
tags:
- geolocation
- image2gps
- upenn
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path:
    - raw/metadata.csv
    - raw/*.JPEG
    - raw/*.JPG
    - raw/*.jpeg
    - raw/*.jpg
---

# Image2GPS: Penn campus walkway photos (CIS 4190/5190 Project A, group {group_id})

Phone photos taken along walkways inside the Project A test region on Penn's campus
(33rd St to 34th St, Walnut St to Spruce St), each labeled with the GPS location where it was taken.

## Contents

| | |
|---|---|
| Photos | {n_images} (`raw/`), plus the {n_baseline} course starter photos in `raw/baseline/` |
| Locations | {n_locations} capture points (photos within 5 m grouped together) |
| Photos per location | median {median_per_loc}, range {min_per_loc} to {max_per_loc} |
| Labels | `raw/metadata.csv`: `file_name, Latitude, Longitude, location_id, split, collector` |

Latitude and longitude are decimal degrees read from each photo's EXIF GPS tags.

## Collection protocol

At each capture point the collector stood on a walkway, held the phone upright with no zoom, and took
about 8 photos while turning in place, then moved 8 to 15 m along the walkway. Originals were transferred
without recompression so that EXIF GPS was preserved.

## Cleaning

Photos without valid GPS, photos outside the region's bounding box, unreadable or non-JPEG files and exact
duplicates (SHA-256) are removed. {n_rejected} photos were rejected.

## Splits

Train / validation / test (including the starter photos) = {split_table}. Splits are made by location, not by photo:
every photo of a capture point is in the same split, so no test location is seen in training.
Split seed = group ID ({group_id}).

## Usage

```python
from datasets import load_dataset
ds = load_dataset("{repo}", split="train")  # image + Latitude/Longitude/location_id/split columns
```

The `raw/` folder has the same layout as the course starter `train/` folder (images + `metadata.csv`
with `file_name, Latitude, Longitude`), so the course baseline code can train on it directly.
"""


def main(repo: str = "nanoking308/cis5450-final-project") -> None:
    frames = []
    for split in ("train", "validation", "test"):
        d = pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")
        d["split"] = split
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    main_df = df[df.collector != "baseline"].copy()
    main_df["file_name"] = main_df.image_path.map(lambda p: Path(p).name)
    meta = main_df.rename(columns={"latitude": "Latitude", "longitude": "Longitude"})
    meta = meta[["file_name", "Latitude", "Longitude", "location_id", "split", "collector"]].sort_values("file_name")
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT / "raw" / "metadata.csv", index=False)

    per_loc = main_df.groupby("location_id").size()
    summary = json.loads((ROOT / "data" / "reports" / "dataset_summary.json").read_text())
    counts = df.groupby("split").agg(images=("image_path", "size"), locations=("location_id", "nunique"))
    split_table = ", ".join(f"{counts.loc[s, 'images']} photos / {counts.loc[s, 'locations']} locations"
                            for s in ("train", "validation", "test"))
    rejected = pd.read_csv(ROOT / "data" / "reports" / "rejected_images.csv")
    card = CARD.format(group_id=summary.get("group_id", 142928), n_images=len(main_df),
                       n_baseline=int((df.collector == "baseline").sum()), n_locations=per_loc.size,
                       median_per_loc=int(per_loc.median()), min_per_loc=int(per_loc.min()),
                       max_per_loc=int(per_loc.max()), n_rejected=len(rejected), split_table=split_table, repo=repo)
    (OUT / "README.md").write_text(card, encoding="utf-8")
    print(f"[hf-meta] {len(meta)} rows -> {OUT / 'raw' / 'metadata.csv'}; card -> {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
