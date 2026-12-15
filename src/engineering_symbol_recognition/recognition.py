"""Phase 10 vector NCC and Phase 15 masked DINOv2 retrieval plus bounded NCC."""

from dataclasses import dataclass
from io import BytesIO
import math

import cv2
import numpy as np

from .document import filter_raster
from .models import DINO, DINO_REVISION, verified_bytes
from .segmentation import square

FIXTURE_GALLERY = "890c88b010ce471ce09bf97674498779519f50b754ec1a3a727a45b0effbfe8c"
DINO_VIEW = "phase15-r4-sigma0.9-square112-border4-imagenet-cls-l2-v1"
VECTOR_POLICY = "phase10-authored-fixture-geometry-v1"
REVIEW_POLICY = "uncalibrated-review-only"
POSE_LIMIT_PX = 512


@dataclass
class DinoEncoder:
    model: object

    @classmethod
    def from_checkpoint(cls, path):
        import torch
        from ._dinov2.models.vision_transformer import vit_small

        data = verified_bytes(path, DINO)
        model = vit_small(img_size=518, patch_size=14, init_values=1.0, block_chunks=0,
                          num_register_tokens=0, interpolate_antialias=False, interpolate_offset=.1)
        model.load_state_dict(torch.load(BytesIO(data), map_location="cpu", weights_only=True), strict=True)
        return cls(model.cpu().eval().requires_grad_(False))

    def embed(self, frames):
        import torch
        from torch.nn import functional as F

        mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        std = torch.tensor([.229, .224, .225])[None, :, None, None]
        batches = []
        with torch.inference_mode():
            for begin in range(0, len(frames), 24):
                values = torch.from_numpy(np.stack(frames[begin:begin + 24])).permute(0, 3, 1, 2).float() / 255
                cls = self.model.forward_features((values - mean) / std)["x_norm_clstoken"]
                batches.append(F.normalize(cls, dim=1).numpy())
        return np.concatenate(batches) if batches else np.empty((0, 384), dtype=np.float32)


def _rotation(image, angle):
    h, w = image.shape[:2]
    edge = int(np.ceil(np.hypot(w, h))) + 4
    canvas = np.full((edge, edge, 3), 255, np.uint8)
    x, y = (edge - w) // 2, (edge - h) // 2
    canvas[y:y+h, x:x+w] = image
    matrix = cv2.getRotationMatrix2D(((edge - 1) / 2,) * 2, angle, 1.)
    frame = cv2.warpAffine(canvas, matrix, (edge, edge), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    xx, yy, w, h = cv2.boundingRect((frame.min(axis=2) < 248).astype(np.uint8))
    return frame[yy:yy+h, xx:xx+w] if w and h else frame


def _ink_features(images):
    gray = np.stack([cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (48, 48),
                                interpolation=cv2.INTER_AREA) for a in images])
    ink = (1 - gray.astype(np.float32) / 255).reshape(len(gray), -1)
    binary = (ink >= .36).astype(np.float32)
    centered = ink - ink.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.maximum(norm, 1e-7), binary


@dataclass
class ReferenceIndex:
    gallery: object
    refs: tuple
    angles: tuple
    features: np.ndarray | None
    geometry: np.ndarray
    shape: np.ndarray

    @classmethod
    def build(cls, gallery, encoder=None):
        keys, angles, frames = [], [], []
        for i, ref in enumerate(gallery.references):
            gray = cv2.cvtColor(cv2.cvtColor(ref.image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            for angle in ref.visual_rotations:
                keys.append(i)
                angles.append(angle)
                frames.append(square(_rotation(gray, angle))[0])
        geometry, shape = _ink_features(frames)
        features = encoder.embed(frames) if encoder else None
        for array in (geometry, shape, features):
            if array is not None:
                array.flags.writeable = False
        return cls(gallery, tuple(keys), tuple(angles), features, geometry, shape)

    def match(self, frame, feature=None):
        visual_order = []
        retrieval = {}
        if feature is not None:
            scores = self.features @ feature
            for i, score in enumerate(scores):
                key = self.refs[i]
                if key not in retrieval or score > retrieval[key][0]:
                    retrieval[key] = (float(score), i)
            visual_order = sorted(retrieval, key=lambda n: (-retrieval[n][0], n))[:5]
            allowed = set(visual_order)
        else:
            allowed = set(self.refs)
        positions = [i for i, ref in enumerate(self.refs) if ref in allowed]
        query, shape = _ink_features([frame])
        scores = self.geometry[positions] @ query[0]
        results = {}
        for i, score in zip(positions, scores, strict=True):
            ref = self.refs[i]
            if ref in results and score <= results[ref]["ncc"]:
                continue
            common = float(shape[0] @ self.shape[i])
            overlap = common / max(1., float(shape[0].sum() + self.shape[i].sum() - common))
            result = _match(self.gallery.references[ref], score, overlap, self.angles[i])
            if visual_order:
                result.update(visual_cosine=retrieval[ref][0], visual_angle_ccw=self.angles[retrieval[ref][1]],
                              visual_rank=visual_order.index(ref) + 1)
            results[ref] = result
        return sorted(results.values(), key=lambda m: (-m["ncc"], m["reference_id"]))[:5]


def _match(ref, ncc, overlap, angle, bbox=None):
    return {
        "reference_id": ref.id, "reference_name": ref.name, "family": ref.family,
        "visual_cosine": None, "visual_angle_ccw": None, "visual_rank": None,
        "ncc": float(np.clip(ncc, -1, 1)), "shape_iou": float(overlap), "geometry_angle_ccw": angle,
        "verified_bbox_raster_px": bbox,
    }


def _sizes(ref, content_size, pixels_per_source_unit):
    native = (ref.native_short_pt * pixels_per_source_unit
              if ref.native_short_pt is not None else content_size)
    seen = set()
    for angle in ref.rotations:
        mask = np.ascontiguousarray(np.rot90(ref.mask, angle // 90))
        h, w = mask.shape
        for scale in ref.scales:
            factor = native * scale / min(h, w)
            size = max(3, round(w * factor)), max(3, round(h * factor))
            key = angle, size
            if max(size) <= POSE_LIMIT_PX and key not in seen:
                seen.add(key)
                resized = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
                if resized.std() >= 1e-5:
                    yield angle, resized


class VectorMatcher:
    """Phase 10 template/search/scoring in bounded candidate windows."""

    def __init__(self, gallery, pixels_per_source_unit):
        self.gallery = gallery
        self.templates = [(ref, list(_sizes(ref, 30, pixels_per_source_unit))) for ref in gallery.references]
        self.region_radius = math.ceil(max(
            (max(mask.shape) / 2 + max(3, .52 * min(mask.shape))
             for _, templates in self.templates for _, mask in templates), default=0,
        )) + 2

    def match_region(self, regions, grid_size, box, *, selection=None, saturation=None):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        radius = self.region_radius
        width, height = grid_size
        min_x, min_y, max_x, max_y = selection or (0, 0, width, height)
        left, top = max(min_x, math.floor(cx - radius)), max(min_y, math.floor(cy - radius))
        right, bottom = min(max_x, math.ceil(cx + radius)), min(max_y, math.ceil(cy + radius))
        if right <= left or bottom <= top:
            return []
        patch = regions.crop((left, top, right, bottom), gray=saturation is None)
        if saturation is not None:
            patch = cv2.cvtColor(filter_raster(patch, saturation), cv2.COLOR_RGB2GRAY)
        matches = self.match(patch, (x0 - left, y0 - top, x1 - left, y1 - top))
        for match in matches:
            x0, y0, x1, y1 = match["verified_bbox_raster_px"]
            match["verified_bbox_raster_px"] = [x0 + left, y0 + top, x1 + left, y1 + top]
        return matches

    def match(self, gray, box):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        height, width = gray.shape
        best_by_family = {}
        for ref, templates in self.templates:
            family = ref.family or ref.id
            for angle, mask in templates:
                h, w = mask.shape
                r = max(3, .52 * min(w, h))
                left = max(0, math.ceil(cx - w / 2 - r))
                top = max(0, math.ceil(cy - h / 2 - r))
                right = min(width, math.floor(cx - w / 2 + r) + w)
                bottom = min(height, math.floor(cy - h / 2 + r) + h)
                if right - left < w or bottom - top < h:
                    continue
                patch = gray[top:bottom, left:right]
                ink = np.minimum((255 - patch.astype(np.float32)) / 235, 1)
                binary = patch < 163
                response = cv2.matchTemplate(ink, mask, cv2.TM_CCOEFF_NORMED)
                expected = mask >= .5
                minimum = max(2, round(np.count_nonzero(expected) * .2))
                counts = cv2.integral(binary.astype(np.uint8))
                occupied = counts[h:, w:] - counts[h:, :-w] - counts[:-h, w:] + counts[:-h, :-w]
                response[occupied < minimum] = -1
                _, ncc, _, (tx, ty) = cv2.minMaxLoc(response)
                observed = binary[ty:ty+h, tx:tx+w]
                shape = np.count_nonzero(observed & expected) / max(1, np.count_nonzero(observed | expected))
                hit = _match(ref, ncc, shape, angle, [left + tx, top + ty, left + tx + w, top + ty + h])
                old = best_by_family.get(family)
                if old is None or (hit["ncc"], hit["shape_iou"]) > (old["ncc"], old["shape_iou"]):
                    best_by_family[family] = hit
        return sorted(best_by_family.values(), key=lambda m: (-m["ncc"], -m["shape_iou"], m["reference_id"]))[:5]


def decision(matches, policy):
    if not matches:
        return "unknown", "no_compatible_reference", None
    first = matches[0]
    margin = first["ncc"] - matches[1]["ncc"] if len(matches) > 1 else None
    if first["ncc"] < .48:
        return "unknown", "insufficient_reference_evidence", margin
    if policy == REVIEW_POLICY:
        return "uncertain", "review_only_uncalibrated_gallery", margin
    if first["ncc"] < .70 or first["shape_iou"] < .54:
        return "uncertain", "insufficient_reference_evidence", margin
    if margin is not None and margin < .035:
        return "uncertain", "competing_graphical_families", margin
    return "accepted", "verified_reference_geometry", margin
