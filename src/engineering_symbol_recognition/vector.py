"""Compact Phase 10 native PDF proposals and local open-stroke grouping."""

from dataclasses import dataclass

import pymupdf as fitz


@dataclass(frozen=True)
class VectorProposal:
    box: tuple
    evidence: dict


def compact_bounds(bounds):
    w, h = bounds.width, bounds.height
    return min(w, h) >= 4 and 9 <= max(w, h) <= 64 and max(w, h) <= 4 * min(w, h)


def _connected_open_paths(paths):
    # Bound components before grouping. Long building lines are not eligible.
    pool = [p for p in paths if p.stroke and p.fill is None
            and 2 <= max(p.bounds.width, p.bounds.height) <= 64
            and not any(op == "Z" for op, _ in p.commands)][:512]
    components = []
    for path in pool:
        box = path.bounds
        hits = [i for i, (bounds, _) in enumerate(components)
                if (fitz.Rect(bounds.x0 - .65, bounds.y0 - .65,
                              bounds.x1 + .65, bounds.y1 + .65) & box).get_area() > 0]
        group = [path.id]
        for i in reversed(hits):
            neighbor, ids = components.pop(i)
            box |= neighbor
            group.extend(ids)
        components.append((box, group))
    return [(rect, ids) for rect, ids in components if len(ids) >= 2 and compact_bounds(rect)]


def _clip_box(rect, viewport):
    return (max(rect.x0, viewport.x0), max(rect.y0, viewport.y0),
            min(rect.x1, viewport.x1), min(rect.y1, viewport.y1))


def propose(page):
    """Prefer Phase 10 closed/fill anchors and group compact strokes if none exist."""
    if page.scene is None:
        return []
    viewport = fitz.Rect(page.scene.page_rect)
    scale = page.metadata["pixels_per_source_unit"]
    candidates = []
    for path in page.scene.paths:
        if not compact_bounds(path.bounds):
            continue
        if path.fill is not None:
            rule = "compact_fill"
        elif path.stroke and any(op == "Z" for op, _ in path.commands):
            rule = "compact_closed_stroke"
        else:
            continue
        rect = _clip_box(path.bounds, viewport)
        if rect[0] < rect[2] and rect[1] < rect[3]:
            candidates.append(VectorProposal(tuple(v * scale for v in rect), {
                "rule": rule, "source_paths": [path.id], "clip_count": len(path.clips),
                "render": "native PDF page clip in the unrotated crop frame",
            }))
    if not candidates:
        for bounds, ids in _connected_open_paths(page.scene.paths):
            rect = _clip_box(bounds, viewport)
            if rect[0] < rect[2] and rect[1] < rect[3]:
                candidates.append(VectorProposal(tuple(v * scale for v in rect), {
                    "rule": "compact_open_stroke_group", "source_paths": ids,
                    "render": "native PDF page clip in the unrotated crop frame",
                }))
    return candidates
