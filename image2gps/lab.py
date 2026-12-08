"""Retrieval experiments: cache images, extract descriptors, evaluate kNN geolocation on two splits."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import preprocess as P  # noqa: E402

LAB = ROOT / "data" / "interim" / "lab"
CACHE = LAB / "images_224.pt"
FEATS = LAB / "feats"
RESULTS = LAB / "results.jsonl"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EARTH_RADIUS_M = 6_371_000.0


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def haversine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def assign_spots(meta: pd.DataFrame, radius_m: float = 6.0, gap_s: float = 90.0) -> np.ndarray:
    ts = pd.to_datetime(meta["timestamp"], errors="coerce", format="mixed")
    order = np.argsort(ts.values.astype("datetime64[s]").astype(np.int64), kind="stable")
    ll = meta[["latitude", "longitude"]].to_numpy()
    spots = np.full(len(meta), -1)
    current, prev = -1, None
    for i in order:
        t = ts.iloc[i]
        if prev is None or pd.isna(t) or pd.isna(ts.iloc[prev]) or \
                (t - ts.iloc[prev]).total_seconds() > gap_s or \
                haversine(ll[i:i + 1], ll[prev:prev + 1])[0] > radius_m:
            current += 1
        spots[i] = current
        prev = i
    return spots


def build_cache() -> None:
    LAB.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    split_of = {}
    for split in ("train", "validation", "test"):
        for p in pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")["image_path"]:
            split_of[p] = split
    meta["split"] = meta["image_path"].map(split_of).fillna("train")
    meta["source"] = "ours"
    starter = pd.read_csv(ROOT / "starter" / "train" / "metadata.csv").rename(
        columns={"file_name": "image_path", "Latitude": "latitude", "Longitude": "longitude"})
    starter["image_path"] = "starter/train/" + starter["image_path"]
    starter = starter[starter["image_path"].map(lambda q: (ROOT / q).is_file())]
    starter["split"], starter["source"], starter["location_id"] = "train", "starter", "starter"
    starter["timestamp"] = pd.NaT
    meta = pd.concat([meta, starter], ignore_index=True)
    meta["spot"] = assign_spots(meta)

    def load(p: str) -> torch.Tensor:
        return P.image_to_tensor(P.load_image(ROOT / p))

    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        x = torch.stack(list(pool.map(load, meta["image_path"])))
    torch.save({"x": x, "latlon": torch.tensor(meta[["latitude", "longitude"]].to_numpy()),
                "meta": meta[["image_path", "source", "split", "location_id", "spot", "timestamp"]].astype(str)
                .to_dict("list")}, CACHE)
    print(f"[cache] {tuple(x.shape)} in {time.time() - t0:.0f}s, {meta['spot'].nunique()} spots")


def load_cache():
    d = torch.load(CACHE, weights_only=False)
    return d["x"], d["latlon"].numpy(), pd.DataFrame(d["meta"])


# ---------------------------------------------------------------- feature extractors
def _hub_dinov2(name: str):
    return torch.hub.load("facebookresearch/dinov2", name, verbose=False)


class DinoDesc(torch.nn.Module):
    def __init__(self, hub_name: str, size: int, mode: str) -> None:
        super().__init__()
        self.net, self.size, self.mode = _hub_dinov2(hub_name), size, mode

    def forward(self, x):
        out = self.net.forward_features(x)
        cls, patches = out["x_norm_clstoken"], out["x_norm_patchtokens"]
        if self.mode == "cls":
            return cls
        gem = patches.mean(1)
        if self.mode == "mean":
            return gem
        return torch.cat([F.normalize(cls, dim=-1), F.normalize(gem, dim=-1)], dim=-1)


def make_extractor(name: str):
    """Returns (module, input_size)."""
    if name.startswith("dinov2"):
        hub, size, mode = name.split(":") if name.count(":") == 2 else (name.split(":")[0], "224", "cls")
        return DinoDesc(hub, int(size), mode), int(size)
    if name.startswith("megaloc"):
        size = int(name.split(":")[1]) if ":" in name else 322
        net = torch.hub.load("gmberton/MegaLoc", "get_trained_model", verbose=False)
        net.backbone.register_forward_hook(lambda m, i, o: (o[0].contiguous(), o[1].contiguous()))
        return net, size
    if name.startswith("tv:"):
        from torchvision import models
        arch = name[3:]
        net = models.get_model(arch, weights=models.get_model_weights(arch).DEFAULT)
        if arch.startswith("convnext"):
            net.classifier[-1] = torch.nn.Identity()
        elif arch.startswith(("resnet", "regnet")):
            net.fc = torch.nn.Identity()
        elif arch.startswith("vit"):
            net.heads = torch.nn.Identity()
        return net, 224
    if name.startswith("clip:"):
        import open_clip
        arch, tag = name[5:].split("@")
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag)
        visual = model.visual
        visual.mean_std = (torch.tensor(model.visual.preprocess_cfg["mean"]).view(1, 3, 1, 1),
                           torch.tensor(model.visual.preprocess_cfg["std"]).view(1, 3, 1, 1))
        return visual, visual.image_size[0] if isinstance(visual.image_size, tuple) else visual.image_size
    raise ValueError(name)


@torch.no_grad()
def extract(name: str, x_u8: torch.Tensor, batch: int = 16, flip: bool = False) -> torch.Tensor:
    dev = device()
    net, size = make_extractor(name)
    net = net.to(dev).eval()
    mean, std = getattr(net, "mean_std", (MEAN, STD))
    mean, std = mean.to(dev), std.to(dev)
    out = []
    t0 = time.time()
    for i in range(0, len(x_u8), batch):
        x = x_u8[i:i + batch].to(dev).float().div_(255)
        if size != 224:
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
        x = (x - mean) / std
        f = net(x).float()
        if flip:
            f = f + net(torch.flip(x, dims=[3])).float()
        out.append(f.cpu())
    feats = torch.cat(out)
    print(f"[feats] {name}: {tuple(feats.shape)} in {time.time() - t0:.0f}s")
    return feats


def feats_path(name: str) -> Path:
    return FEATS / (name.replace(":", "_").replace("/", "_").replace("@", "_") + ".pt")


def get_feats(name: str, x_u8=None) -> torch.Tensor:
    path = feats_path(name)
    if path.exists():
        return torch.load(path)
    if x_u8 is None:
        x_u8, _, _ = load_cache()
    FEATS.mkdir(parents=True, exist_ok=True)
    flip = name.endswith(":flip")
    f = extract(name.removesuffix(":flip"), x_u8, flip=flip)
    torch.save(f, path)
    return f


# ---------------------------------------------------------------- evaluation
def splits(meta: pd.DataFrame, n_folds: int = 5, seed: int = 142928):
    """Yields (split_name, query_idx, gallery_idx)."""
    ours = meta["source"].to_numpy() == "ours"
    test = np.where((meta["split"] == "test").to_numpy() & ours)[0]
    yield "loc_holdout", test, np.setdiff1d(np.arange(len(meta)), test)
    spots = meta["spot"].to_numpy()
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(spots[ours]))
    fold_of = {s: k % n_folds for k, s in enumerate(uniq)}
    for k in range(n_folds):
        q = np.where(ours & np.array([fold_of.get(s, -1) == k for s in spots]))[0]
        yield f"spot_cv{k}", q, np.setdiff1d(np.arange(len(meta)), q)


def knn_predict(q: torch.Tensor, g: torch.Tensor, g_ll: np.ndarray, k: int, temp: float) -> np.ndarray:
    sim = F.normalize(q, dim=1) @ F.normalize(g, dim=1).T
    top, idx = sim.topk(min(k, g.shape[0]), dim=1)
    w = ((top - top[:, :1]) / temp).softmax(dim=1).numpy()
    return (w[..., None] * g_ll[idx.numpy()]).sum(1)


def evaluate_feats(feats: torch.Tensor, latlon: np.ndarray, meta: pd.DataFrame,
                   ks=(1, 3, 5, 10, 20), temps=(0.01, 0.02, 0.05, 1e9)) -> dict:
    res = {}
    for k in ks:
        for t in temps:
            per = {}
            for name, q, g in splits(meta):
                pred = knn_predict(feats[q], feats[g], latlon[g], k, t)
                per[name] = haversine(pred, latlon[q])
            loc = float(per["loc_holdout"].mean())
            cv = np.concatenate([v for n, v in per.items() if n.startswith("spot_cv")])
            res[(k, t)] = {"loc_mean": loc, "loc_median": float(np.median(per["loc_holdout"])),
                           "spot_mean": float(cv.mean()), "spot_median": float(np.median(cv))}
    return res


def report(name: str, feats: torch.Tensor, latlon, meta, note: str = "") -> dict:
    res = evaluate_feats(feats, latlon, meta)
    best_spot = min(res.items(), key=lambda kv: kv[1]["spot_mean"])
    best_loc = min(res.items(), key=lambda kv: kv[1]["loc_mean"])
    row = {"name": name, "dim": int(feats.shape[1]), "note": note,
           "best_spot": {"k": best_spot[0][0], "temp": best_spot[0][1], **best_spot[1]},
           "best_loc": {"k": best_loc[0][0], "temp": best_loc[0][1], **best_loc[1]}}
    print(f"{name:45s} spot mean {best_spot[1]['spot_mean']:6.2f} med {best_spot[1]['spot_median']:5.2f} "
          f"(k={best_spot[0][0]},t={best_spot[0][1]:g}) | loc mean {best_loc[1]['loc_mean']:6.2f} "
          f"med {best_loc[1]['loc_median']:5.2f} (k={best_loc[0][0]},t={best_loc[0][1]:g})")
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache")
    s = sub.add_parser("feats")
    s.add_argument("names", nargs="+")
    sub.add_parser("baselines")
    a = ap.parse_args(argv)
    if a.cmd == "cache":
        build_cache()
    elif a.cmd == "feats":
        x, latlon, meta = load_cache()
        for name in a.names:
            report(name, get_feats(name, x), latlon, meta)
    elif a.cmd == "baselines":
        _, latlon, meta = load_cache()
        for name, q, g in splits(meta):
            pred = np.repeat(latlon[g].mean(0, keepdims=True), len(q), 0)
            print(f"mean-predictor {name}: {haversine(pred, latlon[q]).mean():.2f} m")


if __name__ == "__main__":
    main()
