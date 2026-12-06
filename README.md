# Image2GPS — CIS 4190/5190 Final Project (Group 142928)

Predict where on Penn's campus (33rd–34th St × Walnut–Spruce) a photo was taken.
Leaderboard metric: mean haversine distance in meters (lower is better).

## Layout

| Path | What |
|---|---|
| `data/raw/<collector>/` | **Put original phone photos here** (one folder per person, gitignored) |
| `configs/dataset.json` | Boundary box, grouping radius, split fractions, seed = group ID |
| `image2gps/pipeline.py` | EXIF extraction → validation → location grouping → leakage-free split |
| `image2gps/train.py` | Trains the model in `submission/model.py`, saves best to `submission/model.pt` |
| `submission/` | **Leaderboard files**: `model.py`, `preprocess.py`, `model.pt` |
| `starter/` | Course starter code, evaluator and baseline |

## Setup

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install "torch==2.9.1" torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install numpy pandas scikit-learn pillow pytest
```
(On Colab/GPU, install the CUDA build of torch instead.)

## Workflow

```bash
python -m image2gps.pipeline all          # build data/processed/{train,validation,test}.csv + data/reports/
python -m image2gps.train --epochs 25     # writes submission/model.pt
python starter/eval_project_a.py --model submission/model.py --preprocess submission/preprocess.py \
    --weights submission/model.pt --csv data/processed/test.csv
python -m image2gps.pipeline export-hf    # data/hf_dataset/ for the Hugging Face dataset upload
python -m pytest -q
```

Final submission model (ConvNeXt-T on train+validation, plus a retrieval gallery stored in `model.pt`):

```bash
python -m image2gps.train --train-csv data/processed/train.csv data/processed/validation.csv \
    --val-csv data/processed/test.csv --save-last --epochs 12 --output submission/model_trval.pt
python -m image2gps.gallery --weights submission/model_trval.pt \
    --csv data/processed/train.csv data/processed/validation.csv --output submission/model.pt
```

Exploration (frozen-backbone comparison, ensembles, figures in `data/reports/figures/`):

```bash
python -m image2gps.explore cache                         # 224x224 tensors of every split
python -m image2gps.explore features resnet50 swin_t ...  # or ft:<label>=<checkpoint>[:<backbone>]
python -m image2gps.explore heads                         # kNN / ridge / anchor heads -> data/reports/explore_heads.csv
python -m image2gps.explore combine run2=submission/model_run2.pt effb0=submission/model_effb0.pt:efficientnet_b0
python -m image2gps.eda && python -m image2gps.eda results
```

Check `data/reports/rejected_images.csv` and `location_summary.csv` (flags groups with <6 or >10 photos)
before training. Confirm the boundary in `configs/dataset.json` on a map and set `"confirmed": true`.

## Model

`submission/model.py`: ImageNet-pretrained ConvNeXt-Tiny backbone with two heads in a local
east/north meter frame — softmax over 32 k-means "anchor" locations (weighted average of anchors)
plus a regression residual. Loss = predicted-to-true distance (the leaderboard metric) +
0.3 × anchor cross-entropy. Augmentations target the test set's distribution shifts (lighting,
blur, framing, tilt, occluders); no horizontal flips. All constants are hard-coded and the anchors
are a buffer in `model.pt`, so the grader's loader restores everything. `BACKBONE` in `model.py`
can be switched to `resnet18`, `resnet50` or `efficientnet_b0` (retrain after changing it).

CPU inference ≈ 60 ms/image (7-minute limit ≈ 7,000 images). `model.pt` is ~110 MB and gitignored.

## Photo collection checklist

- iPhone: Settings → Camera → Formats → **Most Compatible** (JPEG); Settings → Privacy → Location
  Services → Camera → **While Using**. Android: camera settings → **Location tags** on.
- Stand on a walkway, hold the phone upright, no zoom, take 8 photos while turning; move 8–15 m.
- Transfer **originals** (USB cable, AirDrop, Google Photos/iCloud "download original").
  Never via iMessage/WhatsApp/Slack/email — they strip the GPS EXIF.
