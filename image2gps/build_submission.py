"""Build submission/model.pt: MegaLoc weights + gallery descriptors of every labeled image."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
from image2gps import lab  # noqa: E402


def megaloc_state() -> dict:
    hub = torch.hub.load("gmberton/MegaLoc", "get_trained_model", verbose=False)
    return {k: v for k, v in hub.state_dict().items()}, hub


@torch.no_grad()
def check_port(net: M.RetrievalNet, hub) -> float:
    hub.eval()
    x = torch.randn(2, 3, M.INPUT_SIZE, M.INPUT_SIZE)
    return float((net.describe(x) - hub(x)).abs().max())


@torch.no_grad()
def describe_all(net: M.RetrievalNet, x_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    net.backbone.to(device).eval()
    net.aggregator.to(device).eval()
    out = []
    for i in range(0, len(x_u8), M.BATCH_SIZE):
        out.append(net.describe(M.normalize_images(x_u8[i:i + M.BATCH_SIZE].to(device))).cpu())
    net.backbone.cpu()
    net.aggregator.cpu()
    return torch.cat(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="submission/model.pt")
    a = ap.parse_args(argv)

    net = M.RetrievalNet()
    state, hub = megaloc_state()
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert set(missing) == {"gallery_desc", "gallery_latlon", "gallery_count"} and not unexpected, (missing, unexpected)
    print(f"[port] max |port - hub| descriptor diff: {check_port(net.eval(), hub):.2e}")

    net.load_state_dict({k: v.float() if v.is_floating_point() and k != "gallery_latlon" else v
                         for k, v in M.export_state_dict(net).items()})
    x, latlon, meta = lab.load_cache()
    if len(x) > M.GALLERY_SIZE:
        raise SystemExit(f"{len(x)} gallery images > GALLERY_SIZE={M.GALLERY_SIZE}")
    t0 = time.time()
    desc = describe_all(net, x, lab.device())
    print(f"[gallery] {tuple(desc.shape)} descriptors in {time.time() - t0:.0f}s")

    for name, q, g in lab.splits(meta):
        pred = lab.knn_predict(desc[q], desc[g], latlon[g], M.KNN_K, M.KNN_TEMP)
        print(f"[eval] {name}: mean {lab.haversine(pred, latlon[q]).mean():.2f} m")

    net = net.cpu()
    net.gallery_desc.zero_()
    net.gallery_latlon.zero_()
    net.gallery_desc[: len(desc)] = desc.half()
    net.gallery_latlon[: len(desc)] = torch.from_numpy(latlon)
    net.gallery_count.fill_(len(desc))
    out = ROOT / a.output
    torch.save(M.export_state_dict(net), out)
    print(f"[done] {out} ({out.stat().st_size / 1e6:.0f} MB), gallery={len(desc)}")


if __name__ == "__main__":
    main()
