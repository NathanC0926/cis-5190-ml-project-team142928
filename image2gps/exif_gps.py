"""Read GPS coordinates and basic metadata from JPEG EXIF."""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image, ImageOps

GPS_IFD = 0x8825
EXIF_IFD = 0x8769
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME = 306
TAG_ORIENTATION = 274


class ImageReadError(Exception):
    """Raised when a file cannot be decoded as an image."""


def _to_float(value: Any) -> float:
    if isinstance(value, tuple) and len(value) == 2:  # (numerator, denominator)
        num, den = value
        return float(num) / float(den)
    return float(value)


def dms_to_decimal(dms: Sequence[Any], ref: str) -> float:
    """Convert EXIF (degrees, minutes, seconds) rationals to signed decimal degrees."""
    if len(dms) != 3:
        raise ValueError(f"Expected 3 DMS components, got {dms!r}")
    degrees, minutes, seconds = (_to_float(v) for v in dms)
    value = degrees + minutes / 60.0 + seconds / 3600.0
    ref = (ref.decode() if isinstance(ref, bytes) else str(ref)).strip().upper()
    if ref in ("S", "W"):
        value = -value
    elif ref not in ("N", "E"):
        raise ValueError(f"Unknown GPS reference {ref!r}")
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_timestamp(raw: Any) -> Optional[str]:
    if not raw:
        return None
    text = raw.decode(errors="ignore") if isinstance(raw, bytes) else str(raw)
    text = text.strip().rstrip("\x00")
    try:
        return datetime.strptime(text, "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None


def read_image_record(path: Path) -> dict:
    """Return latitude/longitude/timestamp/size for one image.

    Latitude/longitude are None when GPS is missing or malformed.
    Width/height are the upright (EXIF-orientation-corrected) dimensions.
    Raises ImageReadError if the file cannot be decoded.
    """
    try:
        with Image.open(path) as img:
            img.load()
            exif = img.getexif()
            upright = ImageOps.exif_transpose(img)
            width, height = upright.size
            image_format = img.format
    except Exception as exc:  # PIL raises many exception types for bad files
        raise ImageReadError(f"{type(exc).__name__}: {exc}") from exc

    lat = lon = None
    gps = exif.get_ifd(GPS_IFD) if exif else {}
    try:
        if gps and all(k in gps for k in (1, 2, 3, 4)):
            lat = dms_to_decimal(gps[2], gps[1])
            lon = dms_to_decimal(gps[4], gps[3])
    except (ValueError, ZeroDivisionError, TypeError):
        lat = lon = None

    exif_ifd = exif.get_ifd(EXIF_IFD) if exif else {}
    timestamp = _parse_timestamp(exif_ifd.get(TAG_DATETIME_ORIGINAL)) or _parse_timestamp(
        exif.get(TAG_DATETIME) if exif else None
    )
    return {
        "latitude": lat,
        "longitude": lon,
        "timestamp": timestamp,
        "width": width,
        "height": height,
        "format": image_format,
        "orientation": int(exif.get(TAG_ORIENTATION, 1)) if exif else 1,
    }
