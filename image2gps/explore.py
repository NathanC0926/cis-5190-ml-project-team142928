"""Exploration: compare frozen backbones x prediction heads on the location-disjoint splits."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "image2gps"))
import geonet as M  # noqa: E402
import preprocess as P  # noqa: E402

SPLITS = ("train", "validation", "test")
INTERIM = ROOT / "data" / "interim"
FEATS = INTERIM / "feats"


def cache_path(split: str) -> Path:
    return INTERIM / f"cache_{split}.pt"


def build_cache() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        t0 = time.time()
        x, y = P.prepare_data(str(ROOT / "data" / "processed" / f"{split}.csv"))
        torch.save({"x": x, "y": y}, cache_path(split))
        print(f"[cache] {split}: {tuple(x.shape)} in {time.time() - t0:.1f}s")


def load_split(split: str):
    d = torch.load(cache_path(split))
    return d["x"], d["y"].numpy()


def _strip(net: nn.Module, attr: str, index: int | None = None) -> nn.Module:
    if index is None:
        setattr(net, attr, nn.Identity())
    else:
        getattr(net, attr)[index] = nn.Identity()
    return net


def torchvision_backbone(name: str) -> nn.Module:
    W = models.get_model_weights(name).DEFAULT
    net = models.get_model(name, weights=W)
    if name.startswith(("resnet", "regnet", "resnext")):
        return _strip(net, "fc")
    if name.startswith(("efficientnet", "mobilenet")):
        return _strip(net, "classifier")
    if name.startswith("convnext"):
        return _strip(net, "classifier", -1)
    if name.startswith(("vit", )):
        return _strip(net, "heads")
    if name.startswith("swin"):
        return _strip(net, "head")
    raise ValueError(name)


def finetuned_backbone(ckpt: Path, backbone: str = M.BACKBONE) -> nn.Module:
    net = M.GeoNet(backbone=backbone, pretrained=False)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return net.backbone


@torch.no_grad()
def embed(net: nn.Module, x_u8: torch.Tensor, batch: int = 32) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(x_u8), batch):
        out.append(net(M.normalize_images(x_u8[i:i + batch])).float().flatten(1))
    return torch.cat(out).numpy()


def extract(names: list[str]) -> None:
    FEATS.mkdir(parents=True, exist_ok=True)
    data = {s: load_split(s)[0] for s in SPLITS}
    for name in names:
        if (FEATS / f"{name}_test.npy").exists():
            print(f"[features] {name}: cached")
            continue
        if name.startswith("ft:"):
            label, rest = name[3:].split("=", 1)
            ckpt, _, backbone = rest.partition(":")
            net, tag = finetuned_backbone(ROOT / ckpt, backbone or M.BACKBONE), f"ft_{label}"
        else:
            net, tag = torchvision_backbone(name), name
        t0 = time.time()
        for split in SPLITS:
            np.save(FEATS / f"{tag}_{split}.npy", embed(net, data[split]).astype(np.float32))
        ms = (time.time() - t0) / sum(len(v) for v in data.values()) * 1000
        print(f"[features] {tag}: dim {np.load(FEATS / f'{tag}_test.npy').shape[1]}, {ms:.1f} ms/img", flush=True)
        del net


def to_xy(latlon: np.ndarray) -> np.ndarray:
    return M.degrees_to_local(torch.from_numpy(latlon)).numpy() * M.COORD_SCALE_M


def dist_m(pred_xy: np.ndarray, true_xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred_xy - true_xy, axis=1)


def l2n(f: np.ndarray) -> np.ndarray:
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def knn_predict(gal_f, gal_xy, q_f, k: int, temp: float) -> np.ndarray:
    sim = l2n(q_f) @ l2n(gal_f).T
    idx = np.argpartition(-sim, kth=min(k, sim.shape[1] - 1), axis=1)[:, :k]
    s = np.take_along_axis(sim, idx, axis=1)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / temp)
    w /= w.sum(axis=1, keepdims=True)
    return (w[..., None] * gal_xy[idx]).sum(axis=1)


def fit_heads(tag: str, y: dict) -> list[dict]:
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    f = {s: np.load(FEATS / f"{tag}_{s}.npy") for s in SPLITS}
    rows = []

    def record(head, params, pred_val, pred_test):
        dv, dt = dist_m(pred_val, y["validation"]), dist_m(pred_test, y["test"])
        rows.append({"backbone": tag, "head": head, "params": params, "val_mean_m": dv.mean(),
                     "val_median_m": np.median(dv), "test_mean_m": dt.mean(), "test_median_m": np.median(dt)})

    best = None
    for k in (1, 3, 5, 10, 20, 40):
        for temp in (0.01, 0.03, 0.1, 1.0):
            v = dist_m(knn_predict(f["train"], y["train"], f["validation"], k, temp), y["validation"]).mean()
            if best is None or v < best[0]:
                best = (v, k, temp)
    _, k, temp = best
    record("knn", f"k={k} T={temp}", knn_predict(f["train"], y["train"], f["validation"], k, temp),
           knn_predict(f["train"], y["train"], f["test"], k, temp))

    sc = StandardScaler().fit(l2n(f["train"]))
    z = {s: sc.transform(l2n(f[s])) for s in SPLITS}

    best = None
    for a in (1, 10, 100, 1000, 3000, 10000):
        r = Ridge(alpha=a).fit(z["train"], y["train"])
        v = dist_m(r.predict(z["validation"]), y["validation"]).mean()
        if best is None or v < best[0]:
            best = (v, a, r)
    record("ridge", f"alpha={best[1]}", best[2].predict(z["validation"]), best[2].predict(z["test"]))

    centers = KMeans(32, n_init=10, random_state=0).fit(y["train"]).cluster_centers_
    lab = np.argmin(((y["train"][:, None] - centers[None]) ** 2).sum(-1), axis=1)
    best = None
    for C in (0.001, 0.01, 0.1):
        clf = LogisticRegression(C=C, max_iter=2000).fit(z["train"], lab)
        pv = clf.predict_proba(z["validation"]) @ centers[clf.classes_]
        v = dist_m(pv, y["validation"]).mean()
        if best is None or v < best[0]:
            best = (v, C, clf)
    clf = best[2]
    record("anchor", f"C={best[1]}", clf.predict_proba(z["validation"]) @ centers[clf.classes_],
           clf.predict_proba(z["test"]) @ centers[clf.classes_])
    return rows


def heads(tags: list[str] | None) -> None:
    import pandas as pd

    y = {s: to_xy(load_split(s)[1]) for s in SPLITS}
    tags = tags or sorted({p.name.rsplit("_", 1)[0] for p in FEATS.glob("*_test.npy") if not p.name.startswith("pred_")})
    dv, dt = (dist_m(np.broadcast_to(y["train"].mean(0), y[s].shape), y[s]) for s in ("validation", "test"))
    rows = [{"backbone": "-", "head": "train-mean", "params": "", "val_mean_m": dv.mean(),
             "val_median_m": np.median(dv), "test_mean_m": dt.mean(), "test_median_m": np.median(dt)}]
    for tag in tags:
        t0 = time.time()
        rows += fit_heads(tag, y)
        print(f"[heads] {tag} done in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("val_mean_m")
    out = ROOT / "data" / "reports" / "explore_heads.csv"
    df.to_csv(out, index=False, float_format="%.2f")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"-> {out}")


@torch.no_grad()
def model_preds(label: str, ckpt: Path, backbone: str) -> dict:
    out = {}
    for split in ("validation", "test"):
        f = FEATS / f"pred_{label}_{split}.npy"
        if not f.exists():
            net = M.GeoNet(backbone=backbone, pretrained=False)
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            net.eval()
            x = load_split(split)[0]
            xy = torch.cat([net(M.normalize_images(x[i:i + 32])) for i in range(0, len(x), 32)])
            np.save(f, xy.numpy() * M.COORD_SCALE_M)
        out[split] = np.load(f)
    return out


def combine(specs: list[str]) -> None:
    y = {s: to_xy(load_split(s)[1]) for s in SPLITS}
    rows, blends = [], {}

    def score(name, pv, pt):
        rows.append({"method": name, "val_mean_m": dist_m(pv, y["validation"]).mean(),
                     "test_mean_m": dist_m(pt, y["test"]).mean(), "test_median_m": np.median(dist_m(pt, y["test"]))})

    for spec in specs:
        label, rest = spec.split("=", 1)
        ckpt, _, backbone = rest.partition(":")
        mp = model_preds(label, ROOT / ckpt, backbone or M.BACKBONE)
        f = {s: np.load(FEATS / f"ft_{label}_{s}.npy") for s in SPLITS}
        best = min(((dist_m(knn_predict(f["train"], y["train"], f["validation"], k, t), y["validation"]).mean(), k, t)
                    for k in (5, 10, 20, 40, 80) for t in (0.01, 0.03, 0.1)))
        kp = {s: knn_predict(f["train"], y["train"], f[s], best[1], best[2]) for s in ("validation", "test")}
        a = min(np.linspace(0, 1, 11), key=lambda a: dist_m(a * mp["validation"] + (1 - a) * kp["validation"],
                                                            y["validation"]).mean())
        bp = {s: a * mp[s] + (1 - a) * kp[s] for s in ("validation", "test")}
        score(f"{label} model", mp["validation"], mp["test"])
        score(f"{label} knn k={best[1]} T={best[2]}", kp["validation"], kp["test"])
        score(f"{label} blend a={a:.1f}", bp["validation"], bp["test"])
        blends[label] = (mp, kp, bp)
    if len(blends) > 1:
        for i, kind in enumerate(("model", "knn", "blend")):
            score(f"ensemble {kind}", *(np.mean([b[i][s] for b in blends.values()], axis=0) for s in ("validation", "test")))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["cache", "features", "heads", "combine"])
    p.add_argument("names", nargs="*")
    a = p.parse_args(argv)
    if a.command == "cache":
        build_cache()
    elif a.command == "features":
        extract(a.names)
    elif a.command == "combine":
        combine(a.names)
    else:
        heads(a.names or None)


if __name__ == "__main__":
    main()
