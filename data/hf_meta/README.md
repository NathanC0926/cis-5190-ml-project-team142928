---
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

# Image2GPS: Penn campus walkway photos (CIS 4190/5190 Project A, group 142928)

Phone photos taken along walkways inside the Project A test region on Penn's campus
(33rd St to 34th St, Walnut St to Spruce St), each labeled with the GPS location where it was taken.

## Contents

| | |
|---|---|
| Photos | 2178 (`raw/`), plus the 10 course starter photos in `raw/baseline/` |
| Locations | 110 capture points (photos within 5 m grouped together) |
| Photos per location | median 16, range 1 to 86 |
| Labels | `raw/metadata.csv`: `file_name, Latitude, Longitude, location_id, split, collector` |

Latitude and longitude are decimal degrees read from each photo's EXIF GPS tags.

## Collection protocol

At each capture point the collector stood on a walkway, held the phone upright with no zoom, and took
about 8 photos while turning in place, then moved 8 to 15 m along the walkway. Originals were transferred
without recompression so that EXIF GPS was preserved.

## Cleaning

Photos without valid GPS, photos outside the region's bounding box, unreadable or non-JPEG files and exact
duplicates (SHA-256) are removed. 0 photos were rejected.

## Splits

Train / validation / test (including the starter photos) = 1616 photos / 79 locations, 234 photos / 17 locations, 338 photos / 17 locations. Splits are made by location, not by photo:
every photo of a capture point is in the same split, so no test location is seen in training.
Split seed = group ID (142928).

## Usage

```python
from datasets import load_dataset
ds = load_dataset("nanoking308/cis5450-final-project", split="train")  # image + Latitude/Longitude/location_id/split columns
```

The `raw/` folder has the same layout as the course starter `train/` folder (images + `metadata.csv`
with `file_name, Latitude, Longitude`), so the course baseline code can train on it directly.
