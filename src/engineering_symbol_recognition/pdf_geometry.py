"""Native PDF scene extraction adapted from BIM-2 Phase 9."""
from dataclasses import dataclass
import re
import time

import pymupdf as fitz
import numpy as np

from .options import STANDARD, InputLimitError
from .vector import compact_bounds


def point(x, y):
    return (float(x), float(y))


def box_values(rect):
    return [round(float(v), 6) for v in rect]


def pad(rect, amount):
    return fitz.Rect(rect.x0 - amount, rect.y0 - amount, rect.x1 + amount, rect.y1 + amount)


def commands(items, close=False):
    """Convert MuPDF's paths to explicit move, line, cubic and close commands."""
    result = []
    end = last_start = None

    def begin(start):
        nonlocal end, last_start
        if end != start:
            if end is not None and end == last_start:
                result.append(("Z", ()))
            result.append(("M", tuple(start)))
            last_start = end = start

    for item in items:
        kind = item[0]
        if kind == "l":
            _, a, b = item
            begin(a)
            result.append(("L", tuple(b)))
            end = b
        elif kind == "c":
            _, a, b, c, d = item
            begin(a)
            result.append(("C", tuple(b) + tuple(c) + tuple(d)))
            end = d
        elif kind in ("re", "qu"):
            if kind == "re":
                _, rect, orientation = item
                order = (rect.tl, rect.tr, rect.br, rect.bl)
                if orientation == -1:
                    order = (rect.tl, rect.bl, rect.br, rect.tr)
            else:
                q = item[1]
                order = (q.ul, q.ur, q.lr, q.ll)
            result.extend([("M", tuple(order[0])), *[("L", tuple(p)) for p in order[1:]], ("Z", ())])
            last_start = end = None
        else:
            raise ValueError(f"Unsupported PDF path primitive {kind!r}")
    if (close or end == last_start) and end is not None and last_start is not None and result[-1][0] != "Z":
        result.append(("Z", ()))
    return tuple(result)


@dataclass
class Clip:
    commands: tuple
    bounds: fitz.Rect
    even_odd: bool = False


@dataclass
class PathInk:
    id: str
    seq: int
    commands: tuple
    bounds: fitz.Rect
    figure_bounds: fitz.Rect
    primitives: tuple
    stroke: tuple | None
    fill: tuple | None
    width: float
    dash: tuple
    phase: float
    cap: int
    join: int
    even_odd: bool
    clips: tuple
    stroke_alpha: float = 1.0
    fill_alpha: float = 1.0


@dataclass
class LabelInk:
    id: str
    seq: int
    text: str
    bounds: fitz.Rect
    origin: tuple
    size: float
    rgb: tuple
    font: str
    portable: bool


@dataclass
class Scene:
    page_number: int
    page_rect: fitz.Rect
    original_rotation: int
    cropbox: fitz.Rect
    media_box: fitz.Rect
    paths: list
    labels: list
    source_rules: list
    image_placements: list
    group_types: dict
    raster: np.ndarray | None
    pixels_per_pt: float
    unsupported: list
    metrics: dict | None = None


def command_bounds(ops):
    # MuPDF can understate the bounds of a compound line path when its
    # subpaths start with independent move commands.
    vertices=[(x,y) for _, coords in ops for x,y in zip(coords[::2],coords[1::2])]
    return fitz.Rect(min(x for x,_ in vertices),min(y for _,y in vertices),
                     max(x for x,_ in vertices),max(y for _,y in vertices))


def color_value(value):
    return tuple(value) if value is not None else None


def colored(ink, minimum):
    if ink is None:
        return False
    peak = max(ink)
    return peak > 0 and (peak - min(ink)) / peak >= minimum


def read_scene(page, page_number, raster_scale, *, render_raster=True, images=None,
               limits=STANDARD, selected=None, saturation=None):
    rotation = page.rotation
    # Geometry is in the original unrotated, crop-relative page frame. The
    # in-memory rotation change aligns raster evidence with that frame.
    if rotation:
        page.set_rotation(0)
    try:
        box = fitz.Rect(page.rect)
        extent = fitz.Rect(selected) if selected is not None else box
        started = time.perf_counter()
        raw = page.get_drawings(extended=True)
        extract_s = time.perf_counter() - started
        primitive_count = sum(len(item.get("items", ())) for item in raw)
        if len(raw) > limits.path_records or primitive_count > limits.primitives:
            raise InputLimitError(
                f"The PDF page exceeds the native vector budget ({limits.path_records:,} path records "
                f"or {limits.primitives:,} primitives). Found {len(raw):,} records and {primitive_count:,} primitives."
            )
        pixels = None
        if render_raster:
            raster = page.get_pixmap(matrix=fitz.Matrix(raster_scale, raster_scale), colorspace=fitz.csGRAY,
                                     alpha=False, annots=False)
            pixels = np.frombuffer(raster.samples, np.uint8).reshape((raster.height, raster.width))
        images = [{k: entry[k] for k in ("width", "height", "bbox", "transform")}
                  for entry in (page.get_image_info() if images is None else images)]
        # The proposal path uses native shapes. Only the legacy small scene needs its text inventory.
        text_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT) if render_raster else {"blocks": []}
        text_order = [i for i, (kind, _) in enumerate(page.get_bboxlog())
                      if kind in {"fill-text", "stroke-text"}] if render_raster else []
    finally:
        if rotation:
            page.set_rotation(rotation)

    grouping_started = time.perf_counter()
    scopes = []
    paths = []
    open_count = 0
    groups = {}
    unsupported = []
    for item in raw:
        layer = item["level"]
        while scopes and scopes[-1][0] >= layer:
            scopes.pop()
        kind = item["type"]
        groups[kind] = groups.get(kind, 0) + 1
        if kind == "clip":
            ops = commands(item["items"], item.get("closePath", False)) if selected is None else ()
            scopes.append((layer, Clip(ops, fitz.Rect(item["scissor"]), bool(item.get("even_odd")))))
            continue
        if kind == "group":
            if item.get("blendmode") not in (None, "Normal") or item.get("opacity", 1) != 1:
                unsupported.append("nontrivial_transparency_group")
            continue
        if saturation is not None and not any(colored(item.get(field), saturation) for field in ("color", "fill")):
            continue
        width = item.get("width") or 0
        if selected is not None and len(item["items"]) == 1:
            bound = pad(fitz.Rect(item["rect"]), max(.015, width / 2))
            if not bound.intersects(extent) or max(bound.width, bound.height) > 64:
                continue
        clips = tuple(clip for _, clip in scopes)
        ops = commands(item["items"], item.get("closePath", False))
        if not ops:
            continue
        figure = command_bounds(ops)
        if any(item.get(key) not in (None,1) for key in ("stroke_opacity","fill_opacity")):
            unsupported.append("nonopaque_paint")
        effective = pad(figure, max(.015, width / 2))
        for clip in clips:
            effective &= clip.bounds
        if effective.is_empty:
            continue
        if selected is not None:
            if not effective.intersects(extent):
                continue
            closed = any(op == "Z" for op, _ in ops)
            if item.get("fill") is not None or closed:
                if not compact_bounds(effective):
                    continue
            else:
                if item.get("color") is None or not 2 <= max(effective.width, effective.height) <= 64 or open_count >= 512:
                    continue
                open_count += 1
        dash = re.search(r"\[([^\]]*)\]\s*([-.\d]+)", item.get("dashes") or "")
        caps = item.get("lineCap") or (0, 0, 0)
        if len(set(caps)) > 1:
            unsupported.append("mixed_stroke_caps")
        paths.append(PathInk(
            id=f"p{item['seqno']:04}",
            seq=item["seqno"], commands=ops,
            bounds=effective, figure_bounds=figure, primitives=tuple(cmd[0] for cmd in item["items"]),
            stroke=color_value(item.get("color")), fill=color_value(item.get("fill")), width=width,
            dash=tuple(float(v) for v in dash[1].split()) if dash else (),
            phase=float(dash[2]) if dash else 0, cap=caps[0], join=int(item.get("lineJoin") or 0),
            even_odd=bool(item.get("even_odd")), clips=clips,
            stroke_alpha=item.get("stroke_opacity") if item.get("stroke_opacity") is not None else 1.0,
            fill_alpha=item.get("fill_opacity") if item.get("fill_opacity") is not None else 1.0,
        ))
    labels = []
    seen = set()
    for block in text_dict["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                value = span["text"].strip()
                if not value:
                    continue
                bounds = fitz.Rect(span["bbox"])
                key = (value, *box_values(bounds))
                if key in seen:
                    continue
                seen.add(key)
                index = len(labels)
                packed = span["color"]
                color = tuple(((packed >> shift) & 255) / 255 for shift in (16, 8, 0))
                portable = (line["dir"] == (1, 0) and line["wmode"] == 0
                            and span["font"] in ("Helvetica", "Arial", "ArialMT")
                            and all(32 <= ord(ch) < 127 for ch in value))
                labels.append(LabelInk(f"t{index:04}", text_order[index] if index < len(text_order) else 100000 + index,
                                       value, bounds, span["origin"], span["size"], color, span["font"], portable))
    metrics = None
    if selected is not None:
        metrics = {"path_records": len(raw), "primitives": primitive_count, "retained_paths": len(paths),
                   "record_types": groups, "full_page_geometry_enumerated": True,
                   "extraction_s": extract_s, "grouping_s": time.perf_counter() - grouping_started}
    return Scene(page_number, extent, rotation, fitz.Rect(page.cropbox), fitz.Rect(page.mediabox), paths, labels,
                 raw if selected is None else [], images, groups, pixels, raster_scale, sorted(set(unsupported)), metrics)
