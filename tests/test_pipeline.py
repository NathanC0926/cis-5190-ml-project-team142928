from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from image2gps.exif_gps import dms_to_decimal, read_image_record
from image2gps.geo import Boundary, haversine_m
from image2gps import pipeline as pl
from tests.helpers import write_gps_jpeg

BOUNDARY = Boundary(39.9497, 39.9540, -75.1942, -75.1888)
LAT0, LON0 = 39.9520, -75.1915
M_LAT = 1 / 111_195.0  # degrees per meter of latitude


@pytest.mark.parametrize("ref,sign", [("N", 1), ("S", -1), ("E", 1), ("W", -1)])
def test_dms_signs(ref, sign):
    assert dms_to_decimal(((39, 1), (57, 1), (720, 100)), ref) == pytest.approx(sign * (39 + 57 / 60 + 7.2 / 3600))


def test_dms_rejects_bad_ref():
    with pytest.raises(ValueError):
        dms_to_decimal((1, 2, 3), "X")


def test_haversine_known_distance():
    assert haversine_m(LAT0, LON0, LAT0 + 100 * M_LAT, LON0) == pytest.approx(100.0, rel=1e-3)


def test_boundary():
    assert BOUNDARY.contains(LAT0, LON0)
    assert not BOUNDARY.contains(39.96, LON0)
    with pytest.raises(ValueError):
        Boundary(1, 0, 0, 1)


def test_read_record_roundtrip(tmp_path):
    p = write_gps_jpeg(tmp_path / "a.jpg", LAT0, LON0, timestamp="2026:10:20 14:03:05", orientation=6)
    rec = read_image_record(p)
    assert rec["latitude"] == pytest.approx(LAT0, abs=1e-7)
    assert rec["longitude"] == pytest.approx(LON0, abs=1e-7)
    assert rec["timestamp"] == "2026-10-20T14:03:05"
    assert (rec["width"], rec["height"]) == (48, 64)  # orientation 6 -> rotated upright


def test_read_record_missing_gps(tmp_path):
    rec = read_image_record(write_gps_jpeg(tmp_path / "b.jpg", None, None))
    assert rec["latitude"] is None and rec["longitude"] is None


def _frame(points):
    return pd.DataFrame([{"image_path": f"img_{i:03d}.jpg", "collector": c, "latitude": lat, "longitude": lon,
                          "timestamp": ts, "file_hash": f"h{i}"} for i, (c, lat, lon, ts) in enumerate(points)])


def test_grouping_five_meter_radius():
    pts = [("a", LAT0, LON0, None), ("a", LAT0 + 3 * M_LAT, LON0, None),  # 3 m apart -> same
           ("a", LAT0 + 20 * M_LAT, LON0, None)]                           # 20 m -> new
    out = pl.group_locations(_frame(pts), radius_m=5.0)
    assert out["location_id"].tolist() == ["loc_0001", "loc_0001", "loc_0002"]


def test_grouping_time_link_keeps_burst_together():
    pts = [("a", LAT0, LON0, "2026-10-20T14:00:00"), ("a", LAT0 + 9 * M_LAT, LON0, "2026-10-20T14:00:20")]
    assert pl.group_locations(_frame(pts), 5.0, 120, 15.0)["location_id"].nunique() == 1
    assert pl.group_locations(_frame(pts), 5.0, 0, 0)["location_id"].nunique() == 2


def test_split_is_deterministic_and_grouped():
    locs = [f"loc_{i:04d}" for i in range(40)]
    fr = {"train": 0.7, "validation": 0.15, "test": 0.15}
    a, b = pl.split_locations(locs, 142928, fr), pl.split_locations(list(reversed(locs)), 142928, fr)
    assert a == b
    counts = pd.Series(a).value_counts()
    assert counts["test"] == 6 and counts["validation"] == 6 and counts["train"] == 28


def test_leakage_detected():
    df = pd.DataFrame({"location_id": ["l1"], "file_hash": ["h"]})
    with pytest.raises(pl.PipelineError):
        pl.check_leakage({"train": df, "test": df})


def test_full_pipeline(tmp_path):
    raw = tmp_path / "data" / "raw"
    seed = 0
    for collector, lon_offset in (("alice", -40), ("bob", 40)):
        for loc in range(6):
            for shot in range(8):
                lat = LAT0 + (loc * 15) * M_LAT + (shot % 2) * 0.5 * M_LAT
                lon = LON0 + lon_offset * M_LAT * 1.3
                ts = f"2026:10:20 14:{loc * 5:02d}:{shot * 5:02d}"
                write_gps_jpeg(raw / collector / f"IMG_{loc}{shot}.jpg", lat, lon, seed=seed, timestamp=ts)
                seed += 1
    write_gps_jpeg(raw / "alice" / "nogps.jpg", None, None, seed=999)
    write_gps_jpeg(raw / "alice" / "far.jpg", 40.0, -75.0, seed=998)
    (raw / "bob" / "copy.jpg").write_bytes((raw / "bob" / "IMG_00.jpg").read_bytes())
    (raw / "bob" / "IMG_9.heic").write_bytes(b"not really heic")

    cfg_src = json.loads((pl.PROJECT_ROOT / "configs" / "dataset.json").read_text())
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "dataset.json").write_text(json.dumps(cfg_src))

    assert pl.main(["all", "--root", str(tmp_path)]) == 0
    rejected = pd.read_csv(tmp_path / "data/reports/rejected_images.csv")
    assert len(rejected) == 4
    meta = pd.read_csv(tmp_path / "data/processed/metadata.csv")
    assert len(meta) == 96 and meta["location_id"].nunique() == 12
    splits = {s: pd.read_csv(tmp_path / f"data/processed/{s}.csv") for s in pl.SPLITS}
    assert sum(len(f) for f in splits.values()) == 96
    assert list(splits["train"].columns) == pl.MODEL_COLUMNS
    sets = [set(f["location_id"]) for f in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    before = {s: f.copy() for s, f in splits.items()}
    assert pl.main(["all", "--root", str(tmp_path)]) == 0
    for s in pl.SPLITS:
        pd.testing.assert_frame_equal(before[s], pd.read_csv(tmp_path / f"data/processed/{s}.csv"))


def test_missing_raw_dir_fails(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "dataset.json").write_text((pl.PROJECT_ROOT / "configs" / "dataset.json").read_text())
    assert pl.main(["extract", "--root", str(tmp_path)]) == 1
