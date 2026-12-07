from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from tests.helpers import write_gps_jpeg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from image2gps import geonet as M  # noqa: E402
from submission import preprocess as P  # noqa: E402


def test_coordinate_roundtrip_is_exact():
    latlon = torch.tensor([[39.95240833333334, -75.19158055555556], [39.9505, -75.1930]], dtype=torch.float64)
    back = M.local_to_degrees(M.degrees_to_local(latlon))
    assert torch.allclose(back, latlon, atol=1e-12)
    assert M.degrees_to_local(torch.tensor([[M.ORIGIN_LAT + 100 / M.M_PER_DEG_LAT, M.ORIGIN_LON]], dtype=torch.float64))[0, 1] == \
        pytest.approx(1.0)


def test_prepare_data_contract(tmp_path):
    write_gps_jpeg(tmp_path / "imgs" / "a.jpg", 39.952, -75.191, size=(400, 300), orientation=6)
    write_gps_jpeg(tmp_path / "imgs" / "b.jpg", 39.951, -75.192, size=(300, 400))
    pd.DataFrame({"file_name": ["imgs/a.jpg", "imgs/missing.jpg", "imgs/b.jpg"],
                  "Latitude": [0.0, 0.0, 0.0], "Longitude": [0.0, 0.0, 0.0]}).to_csv(tmp_path / "m.csv", index=False)
    X, y = P.prepare_data(str(tmp_path / "m.csv"))
    assert X.shape == (3, 3, 224, 224) and X.dtype == torch.uint8
    assert y.shape == (3, 2)


@pytest.mark.parametrize("backbone", ["resnet18"])
def test_model_predicts_degrees_and_loads_checkpoint(tmp_path, monkeypatch, backbone):
    monkeypatch.setattr(M, "BACKBONE", backbone)
    net = M.GeoNet(backbone=backbone)
    net.centers.copy_(M.degrees_to_local(torch.tensor([[39.952, -75.1915]], dtype=torch.float64)).float().expand(M.NUM_CLUSTERS, 2))
    ckpt = tmp_path / "model.pt"
    torch.save(net.state_dict(), ckpt)

    model = M.Model(weights_path="__no_weights__.pth")
    model.model = M.GeoNet(backbone=backbone)
    model.model.load_state_dict(torch.load(ckpt))
    model.eval()
    preds = model.predict([torch.randint(0, 255, (3, 224, 224), dtype=torch.uint8) for _ in range(2)])
    assert len(preds) == 2 and len(preds[0]) == 2
    assert preds[0][0] == pytest.approx(39.952, abs=1e-6) and preds[0][1] == pytest.approx(-75.1915, abs=1e-6)


def test_gallery_blend_and_legacy_checkpoint():
    net = M.GeoNet(backbone="resnet18")
    anchor = torch.tensor([0.5, -0.25])
    net.centers.copy_(anchor.expand(M.NUM_CLUSTERS, 2))
    legacy = {k: v for k, v in net.state_dict().items() if not k.startswith("gallery_")}
    fresh = M.GeoNet(backbone="resnet18")
    fresh.load_state_dict(legacy)
    fresh.eval()
    x = torch.randn(2, 3, 224, 224)
    assert torch.allclose(fresh(x), anchor.expand(2, 2))

    target = torch.tensor([1.0, 1.0])
    fresh.gallery_feats[0] = 1.0
    fresh.gallery_xy[0] = target
    expected = M.BLEND_ALPHA * anchor + (1 - M.BLEND_ALPHA) * target
    assert torch.allclose(fresh(x), expected.expand(2, 2), atol=1e-5)
