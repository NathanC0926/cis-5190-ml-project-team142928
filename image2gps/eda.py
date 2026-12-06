"""Exploratory data analysis of the processed dataset -> data/reports/figures/*.png"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .explore import to_xy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "data" / "reports" / "figures"
SPLIT_COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load() -> pd.DataFrame:
    frames = []
    for split in SPLIT_COLORS:
        d = pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")
        d["split"] = split
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    xy = to_xy(df[["latitude", "longitude"]].to_numpy())
    df["east_m"], df["north_m"] = xy[:, 0], xy[:, 1]
    return df


def hbar(ax, labels, values, color, fmt="{:.1f} m") -> None:
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.6, color=color, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + max(values) * 0.01, yi, fmt.format(v), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels, fontsize=8, color=TEXT)
    ax.grid(axis="y", visible=False)


def results() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rep = ROOT / "data" / "reports"
    prog = pd.read_csv(rep / "model_progression.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    style(ax)
    hbar(ax, prog.model.tolist(), prog.test_mean_m.tolist(), SPLIT_COLORS["train"])
    ax.set_xlabel("mean error on held-out test locations (m, lower is better)", color=TEXT2)
    ax.set_title("Model progression (course evaluator, 328 test photos)", color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "model_progression.png")
    plt.close(fig)

    heads = pd.read_csv(rep / "explore_heads.csv")
    best = heads[heads.backbone != "-"].sort_values("val_mean_m").groupby("backbone", as_index=False).first()
    best = best.sort_values("val_mean_m")
    labels = [f"{b} ({h})" for b, h in zip(best.backbone, best["head"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    style(ax)
    hbar(ax, labels, best.val_mean_m.tolist(), SPLIT_COLORS["train"])
    ax.set_xlabel("validation mean error (m), best of kNN / ridge / anchor head", color=TEXT2)
    ax.set_title("Frozen ImageNet backbones vs fine-tuned (ft_) features", color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "backbone_comparison.png")
    plt.close(fig)
    print(f"-> {FIG}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    loc = df.groupby(["location_id", "split"], as_index=False).agg(
        n=("image_path", "size"), east_m=("east_m", "mean"), north_m=("north_m", "mean"))

    fig, ax = plt.subplots(figsize=(7, 6.5), dpi=150)
    style(ax)
    for split, color in SPLIT_COLORS.items():
        g = loc[loc.split == split]
        ax.scatter(g.east_m, g.north_m, s=12 + 4 * g.n, color=color, edgecolor="white", linewidth=1.5,
                   label=f"{split} ({len(g)} locations, {g.n.sum()} photos)", zorder=3)
    cfg = json.loads((ROOT / "configs" / "dataset.json").read_text())["boundary"]
    (x0, y0), (x1, y1) = to_xy(np.array([[cfg["min_lat"], cfg["min_lon"]], [cfg["max_lat"], cfg["max_lon"]]]))
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1, ec=TEXT2, zorder=1))
    ax.text(x0 + 4, y1 - 4, "boundary filter box", color=TEXT2, fontsize=8, va="top")
    ax.set_aspect("equal")
    ax.set_xlabel("east of origin (m)", color=TEXT2)
    ax.set_ylabel("north of origin (m)", color=TEXT2)
    ax.set_title("Photo locations by split (marker area ~ photos per location)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", markerscale=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "locations_map.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    style(ax)
    counts = loc.n.to_numpy()
    ax.hist(counts, bins=np.arange(0, counts.max() + 5, 5), color=SPLIT_COLORS["train"], edgecolor="white", linewidth=2)
    ax.axvline(np.median(counts), color=TEXT2, ls="--", lw=1)
    ax.text(np.median(counts) + 1, ax.get_ylim()[1] * 0.92, f"median {np.median(counts):.0f}", color=TEXT2, fontsize=8)
    ax.set_xlabel("photos per location", color=TEXT2)
    ax.set_ylabel("locations", color=TEXT2)
    ax.set_title(f"{len(loc)} locations, {len(df)} photos", color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "photos_per_location.png")
    plt.close(fig)

    tr = loc[loc.split == "train"][["east_m", "north_m"]].to_numpy()
    print(f"photos: {df.split.value_counts().to_dict()}")
    print(f"extent: east {df.east_m.min():.0f}..{df.east_m.max():.0f} m, north {df.north_m.min():.0f}..{df.north_m.max():.0f} m")
    for split in ("validation", "test"):
        g = loc[loc.split == split]
        gap = np.linalg.norm(g[["east_m", "north_m"]].to_numpy()[:, None] - tr[None], axis=2).min(1)
        w = np.average(gap, weights=g.n)
        print(f"{split}: nearest-train-location gap  mean {gap.mean():.1f} m  photo-weighted {w:.1f} m  "
              f"max {gap.max():.1f} m")
    print(f"-> {FIG}")


if __name__ == "__main__":
    import sys

    results() if sys.argv[1:] == ["results"] else main()
