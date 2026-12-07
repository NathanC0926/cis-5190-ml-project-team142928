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


def load_geonet(ckpt: Path, backbone: str = M.BACKBONE) -> M.GeoNet:
    state = torch.load(ckpt, map_location="cpu")
    net = M.GeoNet(backbone=backbone, num_clusters=state["centers"].shape[0], pretrained=False)
    net.load_state_dict(state)
    return net


def finetuned_backbone(ckpt: Path, backbone: str = M.BACKBONE) -> nn.Module:
    net = load_geonet(ckpt, backbone)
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


def dba(gal_f: np.ndarray, n: int) -> np.ndarray:
    g = l2n(gal_f)
    idx = np.argsort(-(g @ g.T), axis=1)[:, :n]
    return l2n(g[idx].mean(axis=1))


def vote_predict(gal_f, gal_xy, gal_loc, q_f, k: int, temp: float, top: int) -> np.ndarray:
    sim = l2n(q_f) @ l2n(gal_f).T
    idx = np.argpartition(-sim, kth=min(k, sim.shape[1] - 1), axis=1)[:, :k]
    s = np.take_along_axis(sim, idx, axis=1)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / temp)
    locs, inv = np.unique(gal_loc, return_inverse=True)
    centers = np.stack([gal_xy[inv == i].mean(0) for i in range(len(locs))])
    votes = np.zeros((len(q_f), len(locs)))
    np.add.at(votes, (np.arange(len(q_f))[:, None], inv[idx]), w)
    keep = np.argsort(-votes, axis=1)[:, :top]
    vw = np.take_along_axis(votes, keep, axis=1)
    vw /= vw.sum(axis=1, keepdims=True)
    return (vw[..., None] * centers[keep]).sum(axis=1)


def fit_heads(tag: str, y: dict, trees: bool = True) -> list[dict]:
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

    import pandas as pd
    loc_ids = pd.read_csv(ROOT / "data" / "processed" / "train.csv").location_id.to_numpy()
    for name, gal in (("knn-vote", f["train"]), ("knn-vote+dba", dba(f["train"], 3))):
        best = None
        for k in (5, 10, 20, 40):
            for temp in (0.01, 0.03, 0.1):
                for top in (1, 2, 3):
                    v = dist_m(vote_predict(gal, y["train"], loc_ids, f["validation"], k, temp, top), y["validation"]).mean()
                    if best is None or v < best[0]:
                        best = (v, k, temp, top)
        _, k, temp, top = best
        record(name, f"k={k} T={temp} top={top}", vote_predict(gal, y["train"], loc_ids, f["validation"], k, temp, top),
               vote_predict(gal, y["train"], loc_ids, f["test"], k, temp, top))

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

    if not trees:
        return rows
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    pca = PCA(64, random_state=0).fit(z["train"])
    q = {s: pca.transform(z[s]) for s in SPLITS}

    best = None
    for leaf in (1, 5, 20):
        rf = RandomForestRegressor(300, max_features="sqrt", min_samples_leaf=leaf, n_jobs=4, random_state=0)
        rf.fit(q["train"], y["train"])
        v = dist_m(rf.predict(q["validation"]), y["validation"]).mean()
        if best is None or v < best[0]:
            best = (v, leaf, rf)
    record("random-forest", f"leaf={best[1]}", best[2].predict(q["validation"]), best[2].predict(q["test"]))

    best = None
    for lr, depth in ((0.05, 3), (0.05, None), (0.1, 3)):
        gb = [HistGradientBoostingRegressor(learning_rate=lr, max_depth=depth, max_iter=400, l2_regularization=1.0,
                                            early_stopping=True, random_state=0).fit(q["train"], y["train"][:, i])
              for i in range(2)]
        pred = lambda s: np.stack([m.predict(q[s]) for m in gb], axis=1)
        v = dist_m(pred("validation"), y["validation"]).mean()
        if best is None or v < best[0]:
            best = (v, f"lr={lr} depth={depth}", pred("validation"), pred("test"))
    record("grad-boost", best[1], best[2], best[3])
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
            net = load_geonet(ckpt, backbone)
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


def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    import torch.nn.functional as F

    n, _, h, w = x.shape
    views = [x]
    ch, cw = int(h * 0.9), int(w * 0.9)
    for top, left in ((h - ch) // 2, (w - cw) // 2), (0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw):
        crop = x[:, :, top:top + ch, left:left + cw].float()
        views.append(F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8))
    views.append((x.float() * 0.85).to(torch.uint8))
    views.append((x.float() * 1.15).clamp(0, 255).to(torch.uint8))
    return views


@torch.no_grad()
def tta(spec: str) -> None:
    label, rest = spec.split("=", 1)
    ckpt, _, backbone = rest.partition(":")
    net = load_geonet(ROOT / ckpt, backbone or M.BACKBONE).eval()
    y = {s: to_xy(load_split(s)[1]) for s in SPLITS}

    def run(x):
        feats, xy = [], []
        for i in range(0, len(x), 32):
            f = net.backbone(M.normalize_images(x[i:i + 32]))
            probs = net.cls_head(f).float().softmax(dim=1)
            xy.append(probs @ net.centers.float() + net.reg_head(f).float())
            feats.append(f.float())
        return torch.cat(feats).numpy(), torch.cat(xy).numpy() * M.COORD_SCALE_M

    out = {}
    for split in SPLITS:
        x = load_split(split)[0]
        views = [run(v) for v in (tta_views(x) if split != "train" else [x])]
        out[split] = views
        print(f"[tta] {split}: {len(views)} views", flush=True)
    gal_f, gal_xy = out["train"][0][0], y["train"]
    rows = []
    for name, sel in (("single view", slice(0, 1)), ("8-view TTA", slice(None))):
        res = {}
        for s in ("validation", "test"):
            vs = out[s][sel]
            model_xy = np.mean([v[1] for v in vs], axis=0)
            knn_xy = knn_predict(gal_f, gal_xy, l2n(np.mean([l2n(v[0]) for v in vs], axis=0)), M.KNN_K, M.KNN_TEMP)
            res[s] = (model_xy, knn_xy, M.BLEND_ALPHA * model_xy + (1 - M.BLEND_ALPHA) * knn_xy)
        for i, head in enumerate(("model", "knn", "blend")):
            rows.append({"variant": f"{name} {head}", "val_mean_m": dist_m(res["validation"][i], y["validation"]).mean(),
                         "test_mean_m": dist_m(res["test"][i], y["test"]).mean(),
                         "test_median_m": np.median(dist_m(res["test"][i], y["test"]))})
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["cache", "features", "heads", "combine", "tta"])
    p.add_argument("names", nargs="*")
    a = p.parse_args(argv)
    if a.command == "cache":
        build_cache()
    elif a.command == "features":
        extract(a.names)
    elif a.command == "combine":
        combine(a.names)
    elif a.command == "tta":
        tta(a.names[0])
    else:
        heads(a.names or None)


if __name__ == "__main__":
    main()
