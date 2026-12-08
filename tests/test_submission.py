"""Leaderboard contract tests for submission/model.py and submission/preprocess.py (project spec Section 2)."""
from __future__ import annotations

import ast
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.helpers import write_gps_jpeg

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = ROOT / "submission"
WEIGHTS = SUBMISSION / "model.pt"
ALLOWED_IMPORTS = {"numpy", "pandas", "torch", "torchvision", "sklearn", "cv2", "PIL"}
TIME_LIMIT_S = 7 * 60


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load(SUBMISSION / "model.py", "submission_model_under_test")
P = _load(SUBMISSION / "preprocess.py", "submission_preprocess_under_test")
EVAL = _load(ROOT / "starter" / "eval_project_a.py", "course_evaluator")


@pytest.fixture(scope="module")
def small_csv(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    write_gps_jpeg(root / "imgs" / "a.jpg", 39.952, -75.191, size=(400, 300), orientation=6, seed=1)
    write_gps_jpeg(root / "imgs" / "b.jpg", 39.951, -75.192, size=(300, 400), seed=2)
    write_gps_jpeg(root / "imgs" / "c.jpg", 39.953, -75.190, size=(640, 480), seed=3)
    return root


def _one_row_csv(root: Path, name: str) -> Path:
    csv = root / f"one_{Path(name).stem}.csv"
    pd.DataFrame({"file_name": [name], "Latitude": [0.0], "Longitude": [0.0]}).to_csv(csv, index=False)
    return csv


def _random_net_with_gallery(images_u8: torch.Tensor, latlon: torch.Tensor):
    torch.manual_seed(0)
    net = M.RetrievalNet()
    net.eval()
    with torch.no_grad():
        desc = net.describe(M.normalize_images(images_u8))
    net.gallery_desc.zero_()
    net.gallery_latlon.zero_()
    net.gallery_desc[: len(desc)] = desc.to(net.gallery_desc.dtype)
    net.gallery_latlon[: len(desc)] = latlon.to(net.gallery_latlon.dtype)
    net.gallery_count.fill_(len(desc))
    return net


@pytest.mark.parametrize("image_col", ["image_path", "filepath", "image", "path", "file_name"])
@pytest.mark.parametrize("lat_col,lon_col", [("Latitude", "Longitude"), ("latitude", "longitude"), ("lat", "lon")])
def test_prepare_data_accepts_every_column_alias(small_csv, image_col, lat_col, lon_col):
    csv = small_csv / f"{image_col}_{lat_col}.csv"
    pd.DataFrame({image_col: ["imgs/a.jpg", "imgs/b.jpg"], lat_col: [39.952, 39.951],
                  lon_col: [-75.191, -75.192]}).to_csv(csv, index=False)
    X, y = P.prepare_data(str(csv))
    assert tuple(X.shape) == (2, 3, 224, 224)
    assert torch.allclose(torch.as_tensor(y, dtype=torch.float64),
                          torch.tensor([[39.952, -75.191], [39.951, -75.192]], dtype=torch.float64))


def test_prepare_data_returns_one_input_per_row_in_order_even_for_bad_rows(small_csv):
    csv = small_csv / "with_missing.csv"
    names = ["imgs/c.jpg", "imgs/missing.jpg", "imgs/a.jpg", "imgs/b.jpg"]
    pd.DataFrame({"file_name": names, "Latitude": [0.0] * 4, "Longitude": [0.0] * 4}).to_csv(csv, index=False)
    X, y = P.prepare_data(str(csv))
    assert len(X) == len(names) == len(y)
    assert tuple(X.shape[1:]) == (3, 224, 224)
    single, _ = P.prepare_data(str(_one_row_csv(small_csv, "imgs/a.jpg")))
    assert torch.equal(X[2], single[0])


@pytest.mark.parametrize("factory", ["get_model", "Model", "Model_sentinel"])
def test_model_is_instantiable_without_arguments(factory):
    if factory == "get_model":
        model = M.get_model()
    elif factory == "Model":
        model = M.Model()
    else:
        model = M.Model(weights_path="__no_weights__.pth")
    assert hasattr(model, "predict")


def test_predict_returns_one_degree_pair_per_input(small_csv):
    X, _ = P.prepare_data(str(_one_row_csv(small_csv, "imgs/a.jpg")))
    model = M.Model(weights_path="__no_weights__.pth")
    model.model = _random_net_with_gallery(X, torch.tensor([[39.952, -75.191]], dtype=torch.float64))
    preds = model.predict([X[0], X[0], X[0]])
    assert isinstance(preds, list) and len(preds) == 3
    for lat, lon in preds:
        assert lat == pytest.approx(39.952, abs=1e-9) and lon == pytest.approx(-75.191, abs=1e-9)


def test_retrieval_returns_the_matching_gallery_location(small_csv, monkeypatch):
    csv = small_csv / "gallery.csv"
    pd.DataFrame({"file_name": ["imgs/a.jpg", "imgs/b.jpg", "imgs/c.jpg"], "Latitude": [0.0] * 3,
                  "Longitude": [0.0] * 3}).to_csv(csv, index=False)
    X, _ = P.prepare_data(str(csv))
    latlon = torch.tensor([[39.9501, -75.1901], [39.9512, -75.1912], [39.9523, -75.1923]], dtype=torch.float64)
    model = M.Model(weights_path="__no_weights__.pth")
    model.model = _random_net_with_gallery(X, latlon)
    monkeypatch.setattr(M, "KNN_K", 1)
    preds = np.asarray(model.predict(list(X)))
    assert np.allclose(preds, latlon.numpy(), atol=1e-9)


def test_checkpoint_round_trips_through_course_evaluator_loader(small_csv, tmp_path):
    X, _ = P.prepare_data(str(_one_row_csv(small_csv, "imgs/b.jpg")))
    net = _random_net_with_gallery(X, torch.tensor([[39.951, -75.192]], dtype=torch.float64))
    ckpt = tmp_path / "model.pt"
    torch.save(M.export_state_dict(net), ckpt)

    state = EVAL._normalize_state_dict_keys(torch.load(ckpt, map_location="cpu"))
    expected = M.RetrievalNet().state_dict()
    assert set(state) == set(expected)
    assert all(state[k].shape == expected[k].shape for k in state)

    model = EVAL._instantiate_model(M, weights_path_override="__no_weights__.pth")
    model = EVAL._load_checkpoint(model, str(ckpt))
    lat, lon = model.predict([X[0]])[0]
    assert lat == pytest.approx(39.951, abs=1e-9) and lon == pytest.approx(-75.192, abs=1e-9)


def test_model_loads_weights_next_to_model_py_by_default(small_csv, tmp_path, monkeypatch):
    X, _ = P.prepare_data(str(_one_row_csv(small_csv, "imgs/c.jpg")))
    net = _random_net_with_gallery(X, torch.tensor([[39.953, -75.190]], dtype=torch.float64))
    torch.save(M.export_state_dict(net), tmp_path / "model.pt")
    monkeypatch.setattr(M, "__file__", str(tmp_path / "model.py"))
    lat, lon = M.get_model().predict([X[0]])[0]
    assert lat == pytest.approx(39.953, abs=1e-9) and lon == pytest.approx(-75.190, abs=1e-9)


def test_course_evaluator_runs_end_to_end(small_csv, tmp_path, monkeypatch, capsys):
    csv = small_csv / "e2e.csv"
    pd.DataFrame({"image_path": ["imgs/a.jpg", "imgs/b.jpg"], "lat": [39.952, 39.951],
                  "lon": [-75.191, -75.192]}).to_csv(csv, index=False)
    X, y = P.prepare_data(str(csv))
    net = _random_net_with_gallery(X, torch.as_tensor(y, dtype=torch.float64))
    torch.save(M.export_state_dict(net), tmp_path / "model.pt")
    monkeypatch.setattr(M, "KNN_K", 1)
    monkeypatch.setattr(EVAL, "_dynamic_import", lambda path, name: M if name == "student_model_a" else P)
    monkeypatch.setattr(sys, "argv", ["eval", "--model", "model.py", "--preprocess", "preprocess.py",
                                      "--weights", str(tmp_path / "model.pt"), "--csv", str(csv)])
    EVAL.main()
    out = capsys.readouterr().out
    assert "num_examples: 2" in out
    assert float(out.split("avg_distance_m:")[1].split()[0]) < 1e-3


@pytest.mark.parametrize("path", [SUBMISSION / "model.py", SUBMISSION / "preprocess.py"])
def test_submission_only_imports_grader_packages(path):
    roots = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module.split(".")[0])
    assert roots - set(sys.stdlib_module_names) - ALLOWED_IMPORTS - {"__future__"} == set()


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained submission/model.pt not built")
def test_trained_checkpoint_meets_cpu_time_budget():
    model = M.Model(device="cpu")
    assert int(model.model.gallery_count) > 0
    x = [torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8) for _ in range(16)]
    model.predict(x[:2])
    t0 = time.perf_counter()
    preds = model.predict(x)
    per_image = (time.perf_counter() - t0) / len(x)
    assert len(preds) == len(x)
    assert per_image * 1000 < TIME_LIMIT_S, f"{per_image:.2f}s/image is too slow for 1000 test images"
    for lat, lon in preds:
        assert 39.94 < lat < 39.96 and -75.20 < lon < -75.18
