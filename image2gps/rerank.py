"""Local-feature re-ranking of MegaLoc top-K candidates using patch tokens."""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F

from image2gps import lab

PATCH_FILE = lab.FEATS / "megaloc_322_patches.pt"


@torch.no_grad()
def extract_patches(size: int = 322, batch: int = 16) -> torch.Tensor:
    x_u8, _, _ = lab.load_cache()
    net, _ = lab.make_extractor(f"megaloc:{size}")
    dev = lab.device()
    bb = net.backbone.to(dev).eval()
    out, t0 = [], time.time()
    for i in range(0, len(x_u8), batch):
        x = x_u8[i:i + batch].to(dev).float().div_(255)
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
        x = (x - lab.MEAN.to(dev)) / lab.STD.to(dev)
        patches, _ = bb(x)
        out.append(patches.half().cpu())
    p = torch.cat(out)
    print(f"[patches] {tuple(p.shape)} in {time.time() - t0:.0f}s")
    torch.save(p, PATCH_FILE)
    return p


def local_desc(p: torch.Tensor, pool: int, dim: int, proj: torch.Tensor | None) -> torch.Tensor:
    """[N,C,H,W] -> [N, L, dim] L2-normalized local descriptors."""
    if pool > 1:
        p = F.avg_pool2d(p.float(), pool, ceil_mode=True)
    x = p.float().flatten(2).transpose(1, 2)
    if proj is not None:
        x = x @ proj[:, :dim]
    return F.normalize(x, dim=-1)


def pca(p: torch.Tensor, n: int = 4000) -> tuple[torch.Tensor, torch.Tensor]:
    x = p.float().flatten(2).transpose(1, 2).reshape(-1, p.shape[1])
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:n * 50]]
    mean = x.mean(0)
    _, _, v = torch.linalg.svd(x - mean, full_matrices=False)
    return mean, v.T


def local_scores(qd: torch.Tensor, gd: torch.Tensor, method: str, thr: float) -> torch.Tensor:
    """qd [L,d], gd [K,L,d] -> [K] scores."""
    sim = torch.einsum("ld,kmd->klm", qd, gd)
    if method == "chamfer":
        return sim.max(2).values.mean(1)
    if method == "mnn":
        a = sim.argmax(2)
        b = sim.argmax(1)
        l_idx = torch.arange(sim.shape[1])
        mutual = b.gather(1, a) == l_idx
        good = sim.max(2).values > thr
        return (mutual & good).float().sum(1) / sim.shape[1]
    raise ValueError(method)


def run(glob_feats, loc, latlon, meta, *, K, k, temp, method, lam, thr, ltemp):
    glob_feats = F.normalize(glob_feats.float(), dim=1)
    per = {}
    for name, qi, gi in lab.splits(meta):
        sim = glob_feats[qi] @ glob_feats[gi].T
        top, idx = sim.topk(K, dim=1)
        preds = np.empty((len(qi), 2))
        for r, q in enumerate(qi):
            cand = gi[idx[r].numpy()]
            ls = local_scores(loc[q], loc[cand], method, thr)
            score = top[r] + lam * ls
            s, order = score.sort(descending=True)
            s, order = s[:k], order[:k]
            w = ((s - s[0]) / (temp + lam * ltemp)).softmax(0).double().numpy()
            preds[r] = (w[:, None] * latlon[cand[order.numpy()]]).sum(0)
        per[name] = lab.haversine(preds, latlon[qi])
    cv = np.concatenate([v for n, v in per.items() if n.startswith("spot")])
    return {"loc": float(per["loc_holdout"].mean()), "spot": float(cv.mean()), "spot_med": float(np.median(cv))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "eval"])
    ap.add_argument("--pool", type=int, nargs="+", default=[1])
    ap.add_argument("--dim", type=int, nargs="+", default=[128])
    ap.add_argument("--method", nargs="+", default=["mnn", "chamfer"])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--K", type=int, nargs="+", default=[20])
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--temp", type=float, nargs="+", default=[0.03, 0.05])
    ap.add_argument("--thr", type=float, nargs="+", default=[0.0])
    ap.add_argument("--ltemp", type=float, nargs="+", default=[0.0])
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract_patches()
        return
    _, latlon, meta = lab.load_cache()
    g = lab.get_feats("megaloc:322")
    p = torch.load(PATCH_FILE)
    mean, v = pca(p)
    rows = []
    for pool, dim in itertools.product(a.pool, a.dim):
        pp = p.float() - mean.view(1, -1, 1, 1)
        loc = local_desc(pp, pool, dim, v if dim < p.shape[1] else None)
        for method, lam, K, k, temp, thr, ltemp in itertools.product(a.method, a.lam, a.K, a.k, a.temp, a.thr,
                                                                     a.ltemp):
            if lam == 0 and method != a.method[0]:
                continue
            cfg = dict(pool=pool, dim=dim, method=method, lam=lam, K=K, k=k, temp=temp, thr=thr, ltemp=ltemp)
            r = run(g, loc, latlon, meta, K=K, k=k, temp=temp, method=method, lam=lam, thr=thr, ltemp=ltemp)
            rows.append((cfg, r))
            print(" ".join(f"{kk}={vv}" for kk, vv in cfg.items()),
                  f"| spot {r['spot']:6.2f} med {r['spot_med']:5.2f} | loc {r['loc']:6.2f}", flush=True)
    print("\nBEST:")
    for cfg, r in sorted(rows, key=lambda x: x[1]["spot"] + x[1]["loc"])[:6]:
        print(cfg, r)


if __name__ == "__main__":
    main()
