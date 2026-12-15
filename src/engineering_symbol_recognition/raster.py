"""Phase 14 seed-17 CPU inference with source-pixel reconstruction."""

from dataclasses import dataclass
from io import BytesIO
from tempfile import TemporaryDirectory
import heapq
import itertools
import os

import cv2
import numpy as np
import torch

from .document import InputLimitError, filter_raster
from .options import STRIDE, TILE, STANDARD
from .models import A17, B17, ModelIntegrityError, verified_bytes
from .segmentation import MaskPatch, project_masks

CONFIDENCE = .05
NMS = .60
BATCH = 8

# Ensure Ultralytics housekeeping stays inside this process's temporary directory.
_settings = TemporaryDirectory(prefix="symbol-recognition-yolo-")
os.environ["YOLO_CONFIG_DIR"] = _settings.name
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

from ultralytics.utils import SETTINGS
from ultralytics.nn.tasks import DetectionModel, SegmentationModel
from ultralytics.utils.nms import non_max_suppression

SETTINGS.update({"sync": False})


@dataclass
class RasterProposal:
    box: tuple
    score: float
    tile: dict
    mask: MaskPatch | None


def load_model(path, mode):
    artifact, model_type = (A17, DetectionModel) if mode == "raster_detection" else (B17, SegmentationModel)
    payload = verified_bytes(path, artifact)
    snapshot = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    model = model_type(cfg=snapshot["yaml"], nc=1, verbose=False)
    model.load_state_dict(snapshot["state_dict"], strict=True)
    model.names = {0: "symbol"}
    model = model.to("cpu").float().eval().requires_grad_(False)
    if model.model[-1].nc != 1 or any(m.training for m in model.modules()):
        raise ModelIntegrityError("The checkpoint is incompatible with the expected one-class CPU model.")
    return model


def letterbox(rgb):
    h, w = rgb.shape[:2]
    scale = min(TILE / h, TILE / w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (TILE - width) // 2, (TILE - height) // 2
    canvas = np.full((TILE, TILE, 3), 114, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas, (left, top, width, height, w, h)


def restore_box(box, mapping):
    left, top, width, height, w, h = mapping
    x0, y0, x1, y1 = box
    return tuple(float(v) for v in (
        np.clip((x0 - left) * w / width, 0, w), np.clip((y0 - top) * h / height, 0, h),
        np.clip((x1 - left) * w / width, 0, w), np.clip((y1 - top) * h / height, 0, h),
    ))


def restore_mask(mask, mapping):
    left, top, width, height, w, h = mapping
    mask = mask[top:top + height, left:left + width]
    if (width, height) != (w, h):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return mask.astype(bool)


def _axis(length):
    last = max(0, length - TILE)
    starts = list(range(0, last + 1, STRIDE))
    if starts[-1] != last:
        starts.append(last)
    cut = [0, *((a + TILE + b) // 2 for a, b in zip(starts, starts[1:])), length]
    return list(zip(starts, cut[:-1], cut[1:], strict=True))


def tile_plan(width, height, limit=STANDARD.tiles):
    xs, ys = _axis(width), _axis(height)
    count = len(xs) * len(ys)
    if count > limit:
        raise InputLimitError(f"The page requires {count} tiles at the analysis resolution; the CPU limit is {limit}.")
    return list(itertools.product(xs, ys))


def tiles(rgb):
    h, w = rgb.shape[:2]
    for (x, left, right), (y, top, bottom) in tile_plan(w, h):
        yield rgb[y:y + TILE, x:x + TILE], (x, y, left, top, right, bottom)


def _source_tiles(image, regions, plan, area, *, pdf_gray, saturation):
    ox, oy, end_x, end_y = area
    for (x, left, right), (y, top, bottom) in plan:
        x += ox
        y += oy
        stop_x, stop_y = min(end_x, x + TILE), min(end_y, y + TILE)
        if regions is None:
            pixels = image[y:stop_y, x:stop_x]
        else:
            pixels = regions.crop((x, y, stop_x, stop_y), gray=pdf_gray and saturation is None)
        if saturation is not None:
            pixels = filter_raster(pixels, saturation)
            if pdf_gray:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        yield pixels, (x, y, left + ox, top + oy, right + ox, bottom + oy)


@torch.inference_mode()
def predict_batch(model, mode, images, *, projection="default", confidence=CONFIDENCE):
    frames, mappings = zip(*(letterbox(image) for image in images), strict=True)
    batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().float() / 255.
    out = model(batch)
    segment = mode == "raster_segmentation"
    dimensions, prototypes = out[0] if segment else (out[0], None)
    detections = non_max_suppression(dimensions, conf_thres=confidence, iou_thres=NMS,
                                     agnostic=True, nc=1, max_det=300)
    for i, (rows, mapping) in enumerate(zip(detections, mappings, strict=True)):
        local = []
        # Process smaller mask chunks while preserving the original model batch.
        for start in range(0, len(rows), 24):
            part = rows[start:start + 24]
            masks = project_masks(prototypes[i], part[:, 6:], part[:, :4], (TILE, TILE),
                                  native=(projection == "native")).numpy() if segment else [None] * len(part)
            for row, mask in zip(part.numpy(), masks, strict=True):
                box = restore_box(row[:4], mapping)
                if box[0] < box[2] and box[1] < box[3]:
                    patch = MaskPatch.from_tile(restore_mask(mask, mapping), 0, 0) if mask is not None else None
                    local.append((box, float(row[4]), patch))
        yield mapping, local


def iou(a, b):
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return common / max(1e-10, area_a + area_b - common)


def propose(model, mode, image, *, budget, projection="default", regions=None, grid_size=None,
            progress=None, area=None, limits=STANDARD, confidence=CONFIDENCE, saturation=None,
            pdf_gray=True, telemetry=None):
    if grid_size is None:
        height, width = image.shape[:2]
    else:
        width, height = grid_size
    area = area or (0, 0, width, height)
    plan = tile_plan(area[2] - area[0], area[3] - area[1], limits.tiles)
    pieces = _source_tiles(image, regions, plan, area, pdf_gray=pdf_gray, saturation=saturation)
    total = len(plan)
    candidates = []
    mask_bytes = 0
    sequence = 0
    dropped = 0
    inferred = 0
    for offset in range(0, total, BATCH):
        if progress is not None:
            progress(offset, total)
        group = list(itertools.islice(pieces, BATCH))
        if regions is not None:
            # Uniform PDF tiles carry no symbol strokes. Keep their geometry in
            # the ownership plan while avoiding model proposals on flat ink.
            if pdf_gray:
                group = [(rgb, owner) for rgb, owner in group if rgb[..., 0].min() != rgb[..., 0].max()]
            else:
                group = [(rgb, owner) for rgb, owner in group if np.any(rgb.min((0, 1)) != rgb.max((0, 1)))]
        if not group:
            continue
        inferred += len(group)
        tuning = {} if confidence == CONFIDENCE else {"confidence": confidence}
        predictions = predict_batch(model, mode, [rgb for rgb, _ in group], projection=projection, **tuning)
        for (_, (x, y, left, top, right, bottom)), (mapping, items) in zip(group, predictions, strict=True):
            for box, score, patch in items:
                x0, y0, x1, y1 = box
                if not (left <= x + (x0 + x1) / 2 < right and top <= y + (y0 + y1) / 2 < bottom):
                    continue
                size = 0 if patch is None else patch.pixels.nbytes
                if patch is not None:
                    patch.x += x
                    patch.y += y
                proposal = RasterProposal(
                    (x + x0, y + y0, x + x1, y + y1), score,
                    {"origin_raster_px": [x, y], "ownership_xyxy_px": [left, top, right, bottom],
                     "letterbox_ltrb_input": list(mapping[:2]) + [TILE - mapping[0] - mapping[2],
                                                                 TILE - mapping[1] - mapping[3]],
                     "resized_wh_px": list(mapping[2:4]), "tile_wh_px": list(mapping[4:])}, patch,
                )
                heapq.heappush(candidates, (score, -sequence, size, proposal))
                sequence += 1
                mask_bytes += size
                while len(candidates) > limits.intermediate or mask_bytes > limits.mask_bytes:
                    mask_bytes -= heapq.heappop(candidates)[2]
                    dropped += 1
    if progress is not None:
        progress(total, total)
    selected = []
    beyond = 0
    for _, _, _, candidate in sorted(candidates, reverse=True):
        if all(iou(candidate.box, old.box) < NMS for old in selected):
            if len(selected) == budget:
                beyond += 1
                if telemetry is None:
                    return selected, total, True, inferred
            else:
                selected.append(candidate)
    if telemetry is not None:
        telemetry.update(planned_tiles=total, processed_tiles=inferred, skipped_uniform_tiles=total - inferred,
                         skipped_unprocessed_tiles=0, region_coverage_complete=True,
                         intermediate_candidates_discarded=dropped,
                         candidates_beyond_output_cap=beyond,
                         truncation_reasons=[reason for count, reason in
                                             ((dropped, "intermediate proposal or mask budget"),
                                              (beyond, "final candidate limit")) if count])
    return selected, total, bool(dropped or beyond), inferred
