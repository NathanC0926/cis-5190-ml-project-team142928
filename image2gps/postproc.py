"""Retrieval post-processing experiments on cached descriptors (no query leakage: everything is
computed from gallery-only statistics or from the query itself)."""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from image2gps import lab


def local_xy(latlon: np.ndarray) -> np.ndarray:
    lat0 = np.deg2rad(latlon[:, 0].mean())
    return np.stack([np.deg2rad(latlon[:, 0]) * lab.EARTH_RADIUS_M,
                     np.deg2rad(latlon[:, 1]) * lab.EARTH_RADIUS_M * np.cos(lat0)], 1)


def dba(g: torch.Tensor, m: int, alpha: float) -> torch.Tensor:
    if m <= 1:
        return g
    sim = g @ g.T
    top, idx = sim.topk(m, dim=1)
    w = top.clamp(min=0) ** alpha
    return F.normalize((w.unsqueeze(-1) * g[idx]).sum(1), dim=1)


def qe(q: torch.Tensor, g: torch.Tensor, n: int, alpha: float) -> torch.Tensor:
    if n == 0:
        return q
    top, idx = (q @ g.T).topk(n, dim=1)
    w = top.clamp(min=0) ** alpha
    return F.normalize(q + (w.unsqueeze(-1) * g[idx]).sum(1), dim=1)


def predict(q, g, g_ll, k, temp, radius=0.0):
    top, idx = (q @ g.T).topk(min(k, len(g)), dim=1)
    w = ((top - top[:, :1]) / temp).softmax(dim=1).numpy()
    cand = g_ll[idx.numpy()]
    if radius <= 0:
        return (w[..., None] * cand).sum(1)
    out = np.empty((len(q), 2))
    for i in range(len(q)):
        xy = local_xy(np.concatenate([cand[i], g_ll[:1]]))[:-1]
        near = np.linalg.norm(xy[:, None] - xy[None], axis=-1) < radius
        support = near @ w[i]
        members = near[int(np.argmax(support))]
        ww = w[i] * members
        out[i] = (ww[:, None] * cand[i]).sum(0) / ww.sum()
    return out


def evaluate(feats, latlon, meta, *, k, temp, radius=0.0, dba_m=0, dba_a=1.0, qe_n=0, qe_a=1.0):
    feats = F.normalize(feats.float(), dim=1)
    per = {}
    for name, qi, gi in lab.splits(meta):
        g = dba(feats[gi], dba_m, dba_a)
        q = qe(feats[qi], g, qe_n, qe_a)
        per[name] = lab.haversine(predict(q, g, latlon[gi], k, temp, radius), latlon[qi])
    cv = np.concatenate([v for n, v in per.items() if n.startswith("spot")])
    return {"loc": float(per["loc_holdout"].mean()), "spot": float(cv.mean()),
            "spot_med": float(np.median(cv)), "spot_p90": float(np.percentile(cv, 90)),
            "spot_gt30": float((cv > 30).mean())}


def fmt(cfg, r):
    c = " ".join(f"{k}={v:g}" for k, v in cfg.items())
    return (f"{c:55s} spot {r['spot']:6.2f} med {r['spot_med']:5.2f} p90 {r['spot_p90']:6.2f} "
            f">30m {100 * r['spot_gt30']:4.1f}% | loc {r['loc']:6.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("feats", nargs="+")
    ap.add_argument("--grid", default="basic")
    a = ap.parse_args(argv)
    _, latlon, meta = lab.load_cache()
    feats = sum(F.normalize(lab.get_feats(n).float(), dim=1) for n in a.feats)
    if a.grid == "basic":
        grid = dict(k=[1, 3, 5, 8, 12], temp=[0.01, 0.02, 0.03, 0.05])
    elif a.grid == "consensus":
        grid = dict(k=[5, 10, 20], temp=[0.02, 0.03, 0.05, 0.1], radius=[0, 10, 15, 25])
    elif a.grid == "dba":
        grid = dict(k=[3, 5, 8], temp=[0.03, 0.05], dba_m=[0, 2, 3, 5], qe_n=[0, 1, 2, 3])
    rows = []
    for vals in itertools.product(*grid.values()):
        cfg = dict(zip(grid.keys(), vals))
        r = evaluate(feats, latlon, meta, **cfg)
        rows.append((cfg, r))
        print(fmt(cfg, r), flush=True)
    print("\nBEST by spot:")
    for cfg, r in sorted(rows, key=lambda x: x[1]["spot"])[:5]:
        print(fmt(cfg, r))
    print("BEST by loc:")
    for cfg, r in sorted(rows, key=lambda x: x[1]["loc"])[:3]:
        print(fmt(cfg, r))


if __name__ == "__main__":
    main()
