"""Test helpers: write JPEG files with controlled GPS EXIF."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational


def _dms(value: float):
    value = abs(value)
    deg = int(value)
    minutes_full = (value - deg) * 60
    minutes = int(minutes_full)
    seconds = (minutes_full - minutes) * 60
    return (IFDRational(deg, 1), IFDRational(minutes, 1), IFDRational(round(seconds * 10000), 10000))


def write_gps_jpeg(path: Path, lat: Optional[float], lon: Optional[float], *, seed: int = 0,
                   size=(64, 48), timestamp: Optional[str] = None, orientation: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    if orientation != 1:
        exif[274] = orientation
    if lat is not None and lon is not None:
        gps = exif.get_ifd(0x8825)
        gps[1] = "N" if lat >= 0 else "S"
        gps[2] = _dms(lat)
        gps[3] = "E" if lon >= 0 else "W"
        gps[4] = _dms(lon)
    if timestamp:
        exif.get_ifd(0x8769)[36867] = timestamp
    img.save(path, "JPEG", exif=exif.tobytes())
    return path
