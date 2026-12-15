"""Fractional-box masks and Phase 15 intensity-preserving views."""

# fractional_crop adapts the tensor branch of Ultralytics YOLO 8.4.21
# (ultralytics/utils/ops.py, crop_mask), Copyright (c) Ultralytics.
# It retains fractional coordinates and omits the integer-rounding branch.
# See THIRD_PARTY_NOTICES.md and LICENSE for GNU AGPL version 3.

from dataclasses import dataclass
from base64 import b64encode
import zlib

import cv2
import numpy as np


def fractional_crop(masks, boxes):
    """Ultralytics 8.4.21 fractional branch used for Phase 14 V100 masks (AGPL-3.0)."""
    import torch

    _, height, width = masks.shape
    x0, y0, x1, y1 = torch.chunk(boxes[:, :, None], 4, dim=1)
    xs = torch.arange(width, device=masks.device, dtype=boxes.dtype)[None, None, :]
    ys = torch.arange(height, device=masks.device, dtype=boxes.dtype)[None, :, None]
    return masks * ((xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1))


def project_masks(prototypes, coefficients, boxes, shape, *, native=False):
    """Retain the original mask order: prototype crop, then bilinear upsample."""
    import torch
    from torch.nn import functional as F

    channels, h, w = prototypes.shape
    logits = (coefficients @ prototypes.float().view(channels, -1)).view(-1, h, w)
    if native:
        from ultralytics.utils.ops import scale_masks
        return fractional_crop(scale_masks(logits[None], shape)[0], boxes).gt(0)
    width = w / shape[1]
    height = h / shape[0]
    ratios = torch.tensor([[width, height, width, height]], device=boxes.device)
    cropped = fractional_crop(logits, boxes * ratios)
    return F.interpolate(cropped[None], shape, mode="bilinear")[0].gt(0)


@dataclass
class MaskPatch:
    pixels: np.ndarray
    x: int
    y: int

    @classmethod
    def from_tile(cls, pixels, x, y):
        left, top, w, h = cv2.boundingRect(pixels.astype(np.uint8))
        return cls(pixels[top:top + h, left:left + w].copy(), x + left, y + top)

    def within(self, box):
        x0, y0, x1, y1 = box
        result = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        h, w = self.pixels.shape
        left, top = max(x0, self.x), max(y0, self.y)
        right, bottom = min(x1, self.x + w), min(y1, self.y + h)
        if right > left and bottom > top:
            result[top-y0:bottom-y0, left-x0:right-x0] = self.pixels[
                top-self.y:bottom-self.y, left-self.x:right-self.x]
        return result

    def encoded(self):
        return {
            "origin_raster_px": [self.x, self.y],
            "size_hw": list(self.pixels.shape),
            "encoding": "zlib-packbits-base64-msb-row-major",
            "bytes": b64encode(zlib.compress(np.packbits(self.pixels).tobytes(), 4)).decode("ascii"),
        }


def blend(rgb, alpha):
    return np.clip(np.rint(255 + (rgb.astype(np.float32) - 255) * alpha[..., None]), 0, 255).astype(np.uint8)


def crop_views(rgb, mask):
    views = {"original": rgb}
    if mask is not None:
        gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        feather = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=.9, sigmaY=.9,
                                   borderType=cv2.BORDER_CONSTANT)
        views.update(binary_mask=mask.astype(np.uint8) * 255,
                     masked_grayscale=blend(gray, mask), feathered_grayscale=blend(gray, feather))
    return views


def square(image, size=112, border=4):
    h, w = image.shape[:2]
    scale = (size - 2 * border) / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (size - sw) // 2, (size - sh) // 2
    canvas = np.full((size, size, *image.shape[2:]), 255, dtype=image.dtype)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[y:y + sh, x:x + sw] = cv2.resize(image, (sw, sh), interpolation=interpolation)
    return canvas, {
        "source_size_px": [w, h], "frame_size_px": size, "nominal_scale": scale,
        "paste_xywh": [x, y, sw, sh], "crop_to_frame": [sw / w, 0, 0, sh / h, x, y],
    }
