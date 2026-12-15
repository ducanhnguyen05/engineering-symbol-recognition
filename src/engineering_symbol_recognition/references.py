"""Portable hash-bound reference registries using local image files."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .document import open_png_jpeg
from .segmentation import blend


class ReferenceLibraryError(ValueError):
    pass


@dataclass(frozen=True)
class Reference:
    id: str
    name: str
    image: np.ndarray
    support: np.ndarray
    mask: np.ndarray
    family: str | None
    meaning: str | None
    provenance: str
    rotations: tuple
    visual_rotations: tuple
    scales: tuple
    native_short_pt: float | None
    distinguishing_features: tuple

    def summary(self):
        return {
            "id": self.id, "name": self.name, "family": self.family, "electrical_meaning": self.meaning,
            "provenance": self.provenance, "distinguishing_features": list(self.distinguishing_features),
        }


@dataclass(frozen=True)
class Gallery:
    sha256: str
    references: tuple

    def by_id(self, ref_id):
        return next(ref for ref in self.references if ref.id == ref_id)


def _path_data(path, max_bytes):
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ReferenceLibraryError("A reference library file exceeds its limit.")
    return data


def _asset(root, filename, expected):
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or Path(filename).is_absolute():
        raise ReferenceLibraryError("Reference images must use paths inside the registry folder.")
    data = _path_data(target, 2 * 1024**2)
    if sha256(data).hexdigest() != expected:
        raise ReferenceLibraryError("A reference image digest does not match the registry.")
    with open_png_jpeg(data) as image:
        if image.width * image.height > 1_000_000 or getattr(image, "n_frames", 1) != 1:
            raise ReferenceLibraryError("Reference images must be single-frame and at most one megapixel.")
        return np.array(image.convert("RGBA"))


def _text(value, label, *, optional=False):
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 250:
        raise ReferenceLibraryError(f"Invalid reference {label}.")
    return value


def _reference(root, item):
    raw = _asset(root, item["image"], item["sha256"])
    alpha = raw[..., 3].astype(np.float32) / 255
    rgb = raw[..., :3]
    support = alpha > .25 if alpha.min() < .99 else rgb.min(axis=2) < 225
    if not support.any():
        raise ReferenceLibraryError("A reference image contains no visible foreground.")
    x, y, w, h = cv2.boundingRect(support.astype(np.uint8))
    rgba_crop = np.s_[y:y+h, x:x+w]
    pixels = blend(rgb, alpha)[rgba_crop]
    gray_mask = support[rgba_crop]
    if "mask" in item:
        rgba_mask = _asset(root, item["mask"], item["mask_sha256"])
        mask = rgba_mask[..., 0]
        if mask.shape != support.shape or not np.isin(mask, [0, 255]).all():
            raise ReferenceLibraryError("A reference mask must be binary and aligned with its image dimensions.")
        x, y, w, h = cv2.boundingRect(mask)
        compact_mask = (mask[y:y+h, x:x+w] > 0).astype(np.float32)
    else:
        compact_mask = gray_mask.astype(np.float32)
    if compact_mask.size == 0:
        raise ReferenceLibraryError("A reference mask is empty.")
    angles = tuple(item.get("rotations_ccw", [0, 90, 180, 270]))
    visual = tuple(item.get("visual_rotations_ccw", angles))
    scales = tuple(item.get("scales", [.75, 1, 1.25]))
    short = item.get("native_short_pt")
    if not angles or len(set(angles)) != len(angles) or not set(angles) <= {0, 90, 180, 270}:
        raise ReferenceLibraryError("Geometric reference poses must be unique right-angle rotations.")
    if not visual or len(set(visual)) != len(visual) or not set(visual) <= set(range(0, 360, 45)):
        raise ReferenceLibraryError("Visual reference poses must be unique multiples of 45 degrees.")
    if not 1 <= len(scales) <= 5 or any(not math.isfinite(v) or not .4 <= v <= 2 for v in scales):
        raise ReferenceLibraryError("Reference scales must be within 0.4 to 2.0.")
    if short is not None and (not math.isfinite(short) or not 1 <= short <= 128):
        raise ReferenceLibraryError("The nominal reference short side must be between 1 and 128 points.")
    meaning = item.get("electrical_meaning") if item.get("electrical_meaning_verified") is True else None
    features = tuple(_text(value, "distinguishing feature") for value in item.get("distinguishing_features", ()))
    for image in (pixels, gray_mask, compact_mask):
        image.flags.writeable = False
    return Reference(
        _text(item["id"], "ID"), _text(item["name"], "name"), pixels, gray_mask, compact_mask,
        _text(item.get("family"), "family", optional=True), _text(meaning, "meaning", optional=True),
        _text(item["provenance"], "provenance"), angles, visual, scales, short, features,
    )


def load_gallery(path):
    try:
        path = Path(path).resolve()
        raw = _path_data(path, 256 * 1024)
        manifest = json.loads(raw)
        rows = manifest["references"]
        if manifest["schema_version"] != 1 or not 1 <= len(rows) <= 64:
            raise ReferenceLibraryError("Use a version-1 registry with 1 to 64 references.")
        items = tuple(sorted((_reference(path.parent, row) for row in rows), key=lambda r: r.id))
        if len({item.id for item in items}) != len(items):
            raise ReferenceLibraryError("Reference IDs must be unique.")
        return Gallery(sha256(raw).hexdigest(), items)
    except ReferenceLibraryError:
        raise
    except (OSError, KeyError, TypeError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ReferenceLibraryError("The reference registry is missing or invalid.") from exc
