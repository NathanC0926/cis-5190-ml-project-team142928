"""Figures for the final report (run from the repo root with the project venv)."""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})


def dataset_map() -> None:
    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    split = {}
    for s in ("train", "validation", "test"):
        for p in pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv")["image_path"]:
            split[p] = s
    meta["split"] = meta.image_path.map(split)
    old = pd.read_csv(io.StringIO(subprocess.check_output(
        ["git", "show", "d00c0ec:data/processed/metadata.csv"], cwd=ROOT).decode()))
    meta["batch"] = np.where(meta.file_hash.isin(old.file_hash), "Dec 4", "Dec 6")
    meta.loc[meta.collector == "baseline", "batch"] = "starter"
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    colors = {"train": "#1f77b4", "validation": "#ff7f0e", "test": "#d62728"}
    for s, c in colors.items():
        d = meta[(meta.split == s) & (meta.batch == "Dec 4")]
        ax.scatter(d.longitude, d.latitude, s=4, c=c, label=f"{s} (Dec 4)")
        d = meta[(meta.split == s) & (meta.batch == "Dec 6")]
        ax.scatter(d.longitude, d.latitude, s=10, facecolors="none", edgecolors=c, linewidths=0.5,
                   label=f"{s} (Dec 6)")
    d = meta[meta.batch == "starter"]
    ax.scatter(d.longitude, d.latitude, s=18, marker="*", c="k", label="course starter")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect(1 / np.cos(np.radians(39.9519)))
    ax.ticklabel_format(useOffset=False)
    ax.set_xticks([-75.1925, -75.1915, -75.1905])
    ax.set_yticks([39.9505, 39.9515, 39.9525])
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, loc="center left", bbox_to_anchor=(1.01, 0.5), markerscale=1.2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_map.pdf")


MODELS = [  # (label, spot-CV mean, location-holdout mean), dataset v1, best kNN setting per model
    ("ResNet-18 regression\n(course baseline)", None, None),
    ("ConvNeXt-T\n(ImageNet) kNN", 38.1, 59.5),
    ("DINOv2 ViT-S/14\nCLS kNN", 28.9, 40.1),
    ("DINOv2 ViT-B/14\nCLS kNN", 30.3, 43.8),
    ("DINOv2-reg ViT-B\nCLS+mean kNN", 26.5, 40.8),
    ("MegaLoc @224\nkNN", 13.7, 18.1),
    ("MegaLoc @322\nkNN (final)", 13.0, 16.9),
]


def model_bars() -> None:
    rows = [m for m in MODELS if m[1] is not None]
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.5, 1.75))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.4, label="unseen spot (5-fold)")
    ax.bar(x + 0.2, [r[2] for r in rows], 0.4, label="unseen location (11 locations)")
    for i, r in enumerate(rows):
        ax.text(i - 0.2, r[1] + 0.8, f"{r[1]:.1f}", ha="center", fontsize=6)
        ax.text(i + 0.2, r[2] + 0.8, f"{r[2]:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("mean error (m)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.pdf")


def robustness() -> None:
    path = ROOT / "data" / "interim" / "lab" / "robustness.json"
    if not path.exists():
        print("skip robustness (no results yet)")
        return
    res = json.loads(path.read_text())
    keep = [k for k in res if k.startswith("MegaLoc")]
    if not keep:
        keep = list(res.keys())[:1]
    perts = list(next(iter(res.values())).keys())
    x = np.arange(len(perts))
    fig, ax = plt.subplots(figsize=(6.5, 1.75))
    ax.bar(x, [res[keep[0]][p]["mean"] for p in perts], 0.7, label=keep[0])
    for i, p in enumerate(perts):
        ax.text(i, res[keep[0]][p]["mean"] + 0.5, f"{res[keep[0]][p]['mean']:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x, perts, fontsize=6.5, rotation=20)
    ax.set_ylabel("mean error (m)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "robustness.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["map", "models", "robust"]
    if "map" in which:
        dataset_map()
    if "models" in which:
        model_bars()
    if "robust" in which:
        robustness()
    print("figures ->", FIG)
