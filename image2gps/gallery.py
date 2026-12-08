"""Attach a retrieval gallery to a trained checkpoint (see the retrieval blend in image2gps/geonet.py)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "image2gps"))
import geonet as M  # noqa: E402
import preprocess as P  # noqa: E402


@torch.no_grad()
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--csv", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backbone", default=M.BACKBONE)
    a = p.parse_args(argv)

    net = M.GeoNet(backbone=a.backbone, pretrained=False)
    net.load_state_dict(torch.load(ROOT / a.weights, map_location="cpu"))
    net.eval()

    feats, xy = [], []
    for csv in a.csv:
        x, y = P.prepare_data(str(ROOT / csv))
        for i in range(0, len(x), 32):
            feats.append(F.normalize(net.backbone(M.normalize_images(x[i:i + 32])).float(), dim=1))
        xy.append(M.degrees_to_local(y).float())
        print(f"[gallery] {csv}: {len(x)} images")
    feats, xy = torch.cat(feats), torch.cat(xy)
    if len(feats) > M.GALLERY_SIZE:
        raise SystemExit(f"{len(feats)} gallery images > GALLERY_SIZE={M.GALLERY_SIZE}; raise it in geonet.py")
    net.gallery_feats.zero_()
    net.gallery_xy.zero_()
    net.gallery_feats[: len(feats)] = feats
    net.gallery_xy[: len(xy)] = xy
    torch.save(net.state_dict(), ROOT / a.output)
    print(f"[gallery] {len(feats)}/{M.GALLERY_SIZE} rows -> {a.output}")


if __name__ == "__main__":
    main()
