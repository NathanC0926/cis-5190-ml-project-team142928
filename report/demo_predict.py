"""Three on-camera predictions for the video.

Uses the MegaLoc code from commit d00c0ec and the submitted 1,792-photo weights.
The three photos were taken on Dec 6, so they are not in that gallery.
"""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "interim" / "lab" / "model_v1_1792.pt"
PHOTOS = [
    ("IMG_8784.JPG", ROOT / "data/raw/hf_upload/IMG_8784.JPG", 39.952358, -75.192147),
    ("IMG_8670.JPG", ROOT / "data/raw/hf_upload/IMG_8670.JPG", 39.951194, -75.191636),
    ("IMG_8691.JPG", ROOT / "data/raw/hf_upload/IMG_8691.JPG", 39.951119, -75.190850),
]


def haversine(pred, true) -> float:
    p1, l1, p2, l2 = map(np.radians, (pred[0], pred[1], true[0], true[1]))
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return float(2 * 6_371_000 * np.arcsin(np.sqrt(min(1.0, h))))


def load_model():
    source = subprocess.check_output(["git", "show", "d00c0ec:submission/model.py"], cwd=ROOT)
    path = Path(tempfile.mkdtemp()) / "model.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("submitted_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model(weights_path=WEIGHTS, device="cpu")


def main() -> None:
    model = load_model()
    preds = model.predict([str(path) for _, path, _, _ in PHOTOS])
    print(f"{'photo':<14} {'predicted':>22} {'true':>22} {'error':>8}")
    for (name, _, lat, lon), pred in zip(PHOTOS, preds):
        err = haversine(pred, (lat, lon))
        print(f"{name:<14} {pred[0]:9.5f},{pred[1]:10.5f} {lat:9.5f},{lon:10.5f} {err:6.1f} m")


if __name__ == "__main__":
    main()
