# Image2GPS — CIS 4190/5190 Final Project (Group 142928)

Predict where on Penn's campus (33rd–34th St × Walnut–Spruce) a photo was taken.
Leaderboard metric: mean haversine distance in meters (lower is better).

## Layout

| Path | What |
|---|---|
| `data/raw/<collector>/` | **Put original phone photos here** (one folder per person, gitignored) |
| `configs/dataset.json` | Boundary box, grouping radius, split fractions, seed = group ID |
| `image2gps/pipeline.py` | EXIF extraction → validation → location grouping → leakage-free split |
| `image2gps/build_submission.py` | Builds `submission/model.pt`: MegaLoc weights + gallery descriptors |
| `image2gps/lab.py`, `postproc.py`, `rerank.py` | Retrieval experiments (image cache, descriptors, kNN evaluation) |
| `image2gps/geonet.py`, `train.py`, `gallery.py` | Earlier ConvNeXt regression model and its training script |
| `submission/` | **Leaderboard files**: `model.py`, `preprocess.py`, `model.pt` |
| `starter/` | Course starter code, evaluator and baseline |
| `demo/app.py` | Gradio demo using the submission model |
| `report/` | Final report and figure script |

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
python -m image2gps.lab cache             # 224x224 cache of every labeled image (data/interim/lab/)
python -m image2gps.build_submission      # writes submission/model.pt
python starter/eval_project_a.py --model submission/model.py --preprocess submission/preprocess.py \
    --weights submission/model.pt --csv data/processed/test.csv
python -m image2gps.pipeline export-hf    # data/hf_dataset/ for the Hugging Face dataset upload
python -m pytest -q
```

Earlier ConvNeXt-T model (`image2gps/geonet.py`), trained on train+validation with a retrieval gallery:

```bash
python -m image2gps.train --train-csv data/processed/train.csv data/processed/validation.csv \
    --val-csv data/processed/test.csv --save-last --epochs 12 --output submission/model_trval.pt
python -m image2gps.gallery --weights submission/model_trval.pt \
    --csv data/processed/train.csv data/processed/validation.csv --output submission/model_convnext.pt
```

Exploration for the ConvNeXt model (frozen-backbone comparison, ensembles, figures in `data/reports/figures/`):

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

`submission/model.py`: MegaLoc (DINOv2 ViT-B/14 + SALAD aggregation, re-implemented in plain PyTorch)
computes an 8448-d descriptor at 322x322. The prediction is a softmax-weighted average (k = 5,
T = 0.03) of the coordinates of the most similar gallery photos. The gallery descriptors and
coordinates are buffers in `model.pt`, so the grader's loader restores the whole predictor.
`model.pt` is gitignored; rebuild it with `python -m image2gps.build_submission`.

## Photo collection checklist

- iPhone: Settings → Camera → Formats → **Most Compatible** (JPEG); Settings → Privacy → Location
  Services → Camera → **While Using**. Android: camera settings → **Location tags** on.
- Stand on a walkway, hold the phone upright, no zoom, take 8 photos while turning; move 8–15 m.
- Transfer **originals** (USB cable, AirDrop, Google Photos/iCloud "download original").
  Never via iMessage/WhatsApp/Slack/email — they strip the GPS EXIF.
