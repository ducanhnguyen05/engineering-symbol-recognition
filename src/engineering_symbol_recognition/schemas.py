"""Structured v0.1 page results and export helpers."""

from collections import Counter
import csv
from dataclasses import dataclass, field
from typing import Callable
from io import StringIO
import json

import numpy as np


@dataclass
class CachedCrops:
    png: dict

    def __call__(self, box):
        from .document import open_png_jpeg

        with open_png_jpeg(self.png[tuple(box)]) as image:
            return np.array(image)


@dataclass
class AnalysisResult:
    document: dict
    page: dict
    mode: str
    status: str
    configuration: dict
    provenance: dict
    timings_s: dict
    candidates: list
    image: np.ndarray = field(repr=False)
    gallery: object = field(default=None, repr=False)
    masks: dict = field(default_factory=dict, repr=False)
    crop_source: Callable | None = field(default=None, repr=False)

    @property
    def counts(self):
        decisions = Counter(candidate["decision"] for candidate in self.candidates)
        accepted = Counter(c["identity"]["id"] for c in self.candidates if c["identity"] is not None)
        return {
            "generated": len(self.candidates), "accepted": decisions["accepted"],
            "uncertain": decisions["uncertain"], "unknown": decisions["unknown"],
            "not_evaluated": decisions["not_evaluated"], "accepted_by_reference": dict(accepted),
        }

    def to_dict(self):
        return {
            "schema_version": "0.1", "document": self.document, "page": self.page, "mode": self.mode,
            "status": self.status, "configuration": self.configuration, "provenance": self.provenance,
            "timings_s": self.timings_s, "counts": self.counts, "candidates": self.candidates,
        }

    def to_json(self):
        return json.dumps(self.to_dict(), allow_nan=False, ensure_ascii=False, indent=2) + "\n"

    def to_csv(self):
        fields = (
            "schema_version", "document_sha256", "page", "page_index", "mode", "candidate_id",
            "source_coordinate_system", "source_x0", "source_y0", "source_x1", "source_y1", "native_pdf_box_json",
            "proposal_route", "detection_score", "mask_available", "mask_projection", "decision", "reason",
            "identity_id", "identity_name", "visual_cosine", "geometry_ncc", "geometry_shape_iou",
            "reference_matches_json", "geometry_margin", "decision_policy", "model_sha256", "encoder_sha256",
            "reference_gallery_sha256", "candidate_s", "analysis_wall_s", "configuration_json",
        )
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for c in self.candidates:
            bbox = c["source_bbox"]
            best = c["matches"][0] if c["matches"] else {}
            identity = c["identity"] or {}
            writer.writerow(dict(
                schema_version="0.1", document_sha256=self.document["sha256"],
                page=self.page["page"], page_index=self.page["page_index"], mode=self.mode,
                candidate_id=c["id"], source_coordinate_system=c["source_coordinate_system"],
                source_x0=bbox[0], source_y0=bbox[1], source_x1=bbox[2], source_y1=bbox[3],
                native_pdf_box_json=json.dumps(c["native_pdf_bbox"]), proposal_route=c["proposal_route"],
                detection_score=c["detection_score"], mask_available=c["mask_available"],
                mask_projection=self.configuration.get("mask_projection"), decision=c["decision"], reason=c["reason"],
                identity_id=_csv_text(identity.get("id")), identity_name=_csv_text(identity.get("name")),
                visual_cosine=best.get("visual_cosine"), geometry_ncc=best.get("ncc"),
                geometry_shape_iou=best.get("shape_iou"),
                reference_matches_json=json.dumps(c["matches"], allow_nan=False, ensure_ascii=False),
                geometry_margin=c["geometry_margin"], decision_policy=self.configuration["decision_policy"],
                model_sha256=self.provenance.get("checkpoint_sha256"),
                encoder_sha256=self.provenance.get("encoder_sha256"),
                reference_gallery_sha256=self.provenance.get("reference_gallery_sha256"),
                candidate_s=c["recognition_s"], analysis_wall_s=self.timings_s["wall_s"],
                configuration_json=json.dumps(self.configuration, allow_nan=False),
            ))
        return output.getvalue()

    def views(self, candidate_id):
        from .segmentation import crop_views

        candidate = next(c for c in self.candidates if c["id"] == candidate_id)
        x0, y0, x1, y1 = candidate["crop_raster_px"]
        mask = self.masks.get(candidate_id)
        box = (x0, y0, x1, y1)
        rgb = self.crop_source(box) if self.crop_source is not None else self.image[y0:y1, x0:x1]
        return crop_views(rgb, mask.within(box) if mask is not None else None)


def _csv_text(value):
    """Keep local library text from being interpreted as a spreadsheet formula."""
    return ("'" + value if value and value.lstrip().startswith(("=", "+", "-", "@")) else value)
