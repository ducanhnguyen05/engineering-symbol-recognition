"""Shared analysis entry point for Python, CLI and the local app."""

from collections import OrderedDict
from pathlib import Path
from threading import RLock
import math
import time

import cv2

from .document import PDF_COORDS, InputLimitError, load_page
from .options import DEFAULT, workload
from .models import A17, B17, DINO, DINO_REVISION, ModelConfig, model_present
from .recognition import (DINO_VIEW, FIXTURE_GALLERY, REVIEW_POLICY, VECTOR_POLICY, DinoEncoder,
                          ReferenceIndex, VectorMatcher, decision)
from .references import Gallery, load_gallery
from .schemas import AnalysisResult
from .segmentation import crop_views, square
from .vector import propose as vector_propose

MODES = ("vector", "raster_detection", "raster_segmentation")
CPU_THREADS = 4


def _bounded_iou(a, b):
    # This geometry helper keeps the checkpoint-free vector module free of Torch.
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return x * y / max(1e-10, area(a) + area(b) - x * y)


def _crop_bounds(box, page):
    w, h = page.grid_size
    return (max(0, math.floor(box[0])), max(0, math.floor(box[1])),
            min(w, math.ceil(box[2])), min(h, math.ceil(box[3])))


def _candidate(number, mode, page, box, matches, policy, evidence, *, score, patch,
               gallery, elapsed, skip=None, normalization=None):
    decision_value, reason, margin = ("not_evaluated", skip, None) if skip else decision(matches, policy)
    if gallery is not None and decision_value == "accepted":
        identity = gallery.by_id(matches[0]["reference_id"]).summary()
    else:
        identity = None
    original = page.source_box(box)
    for hit in matches:
        found = hit["verified_bbox_raster_px"]
        hit["verified_source_bbox"] = page.source_box(found) if found else None
    return {
        "id": f"C{number:03d}", "page": page.metadata["page"], "page_index": page.metadata["page_index"],
        "source_coordinate_system": page.metadata["source_coordinate_system"], "source_bbox": original,
        "native_pdf_bbox": page.native_box(original), "proposal_bbox_raster_px": list(box),
        "crop_raster_px": list(_crop_bounds(box, page)),
        "proposal_route": mode, "proposal_evidence": evidence, "detection_score": score,
        "mask_available": patch is not None, "mask": patch.encoded() if patch is not None else None,
        "normalization": normalization, "matches": matches, "geometry_margin": margin,
        "decision": decision_value, "reason": reason, "identity": identity, "recognition_s": elapsed,
    }


def _deduplicate_vector(candidates):
    accepted = sorted((c for c in candidates if c["decision"] == "accepted"),
                      key=lambda c: (-c["matches"][0]["ncc"], -c["matches"][0]["shape_iou"], c["id"]))
    seen = []
    for c in accepted:
        bounds = c["matches"][0]["verified_bbox_raster_px"]
        similar = next((other for other in seen
                        if _bounded_iou(bounds, other["matches"][0]["verified_bbox_raster_px"]) > .4), None)
        if similar is None:
            seen.append(c)
        else:
            c.update(decision="uncertain", reason="overlap_with_stronger_vector_candidate",
                     identity=None, duplicate_of=similar["id"])


class Engine:
    """Reusable CPU models and read-only gallery indexes; uploads live in the result."""

    def __init__(self, models=None):
        self.models = models if models is not None else ModelConfig.from_environment()
        self._networks = {}
        self._encoder = None
        self._indexes = OrderedDict()
        self._lock = RLock()
        cv2.setNumThreads(1)

    def availability(self):
        return {
            "vector": {"available": True, "requirement": "PDF page with vector paths"},
            "raster_detection": {"available": model_present(self.models.a17, A17), "requirement": "trusted local A17.pt"},
            "raster_segmentation": {"available": model_present(self.models.b17, B17), "requirement": "trusted local B17.pt"},
            "visual_retrieval": {"available": model_present(self.models.dino, DINO),
                                 "requirement": "official DINOv2 ViT-S/14 checkpoint"},
        }

    def _index(self, gallery, use_dino):
        key = (gallery.sha256, DINO.sha256 if use_dino else None, DINO_REVISION if use_dino else None,
               DINO_VIEW if use_dino else "raw-grayscale-square112-ncc48-v1")
        if key in self._indexes:
            self._indexes.move_to_end(key)
            return self._indexes[key]
        if use_dino and self._encoder is None:
            self._encoder = DinoEncoder.from_checkpoint(self.models.dino)
        value = ReferenceIndex.build(gallery, self._encoder if use_dino else None)
        self._indexes[key] = value
        if len(self._indexes) > 4:
            self._indexes.popitem(last=False)
        return value

    def analyze(self, content, *, page=1, mode="vector", references=None, native_mask=False, progress=None,
                options=DEFAULT):
        if mode not in MODES:
            raise ValueError(f"Unknown analysis mode. Choose from {', '.join(MODES)}.")
        if native_mask and mode != "raster_segmentation":
            raise ValueError("Native mask projection is only available for raster segmentation.")
        started = time.perf_counter()

        def report(fraction, message):
            if time.perf_counter() - started > options.limits.seconds:
                raise InputLimitError(f"Analysis reached its {options.limits.seconds}-second CPU budget. Try a smaller region or lower DPI.")
            if progress is not None:
                progress(fraction, message)

        report(.02, "Preparing the selected page")
        document, drawing = load_page(content, page, vector=(mode == "vector"), options=options)
        estimate = workload(drawing.metadata, options, raster=mode != "vector")
        prepared = time.perf_counter()
        gallery = references if references is None or isinstance(references, Gallery) else load_gallery(Path(references))
        with self._lock:
            report(.10, "Preparing recognition")
            if mode == "vector":
                result = self._vector(document, drawing, gallery, started, prepared, report, options, estimate)
            else:
                result = self._raster(document, drawing, mode, gallery, native_mask, started, prepared, report, options, estimate)
            if options != DEFAULT:
                result.configuration.update(processing_profile=options.profile,
                                            source_region=estimate["source_region"],
                                            analysis_raster_region_px=estimate["analysis_raster_region_px"],
                                            analysis_dimensions_px=estimate["analysis_dimensions_px"],
                                            effective_dpi=estimate["effective_dpi"],
                                            experimental_minimum_saturation=options.saturation)
            report(1., "Analysis complete")
            return result

    def _vector(self, document, page, gallery, started, prepared, report, options, estimate):
        proposals = vector_propose(page)
        budget = options.limits.candidates
        selected = proposals[:budget]
        points = time.perf_counter()
        policy = (VECTOR_POLICY if gallery and gallery.sha256 == FIXTURE_GALLERY
                  and options.dpi == 144 and options.saturation is None else REVIEW_POLICY)
        matcher = VectorMatcher(gallery, page.metadata["pixels_per_source_unit"]) if gallery and selected else None
        candidates = []
        for i, proposal in enumerate(selected, 1):
            start = time.perf_counter()
            if matcher and page.regions:
                selection = estimate["analysis_raster_region_px"] if options.region is not None else None
                matches = matcher.match_region(page.regions, page.grid_size, proposal.box,
                                               selection=selection, saturation=options.saturation)
            else:
                matches = matcher.match(page.scene.raster, proposal.box) if matcher else []
            if i % 12 == 0 or i == len(selected):
                report(.15 + .80 * i / len(selected), f"Checking vector candidate {i} of {len(selected)}")
            candidates.append(_candidate(i, "vector", page, proposal.box, matches, policy, proposal.evidence,
                                         score=None, patch=None, gallery=gallery, elapsed=time.perf_counter() - start,
                                         skip=None if matcher else "reference_library_not_supplied"))
        _deduplicate_vector(candidates)
        config = {"decision_policy": policy if gallery else "localization_only",
                  "candidate_budget": budget, "candidate_budget_reached": len(proposals) > len(selected)}
        if options != DEFAULT or len(proposals) > len(selected):
            config.update(candidates_beyond_output_cap=len(proposals) - len(selected),
                          region_coverage_complete=True, truncation_reasons=(
                              ["final candidate limit"] if len(proposals) > len(selected) else []))
        status = "vector_input_required" if page.scene is None else (
            "no_vector_paths" if not page.scene.paths and not
            (page.scene.metrics and page.scene.metrics["path_records"]) else "complete")
        return _result(document, page, "vector", status, gallery, config, {}, started, prepared, points, candidates)

    def _raster(self, document, page, mode, gallery, native, started, prepared, report, options, estimate):
        from .models import verified_bytes

        path = self.models.a17 if mode == "raster_detection" else self.models.b17
        if path is None or not Path(path).is_file():
            artifact = A17 if mode == "raster_detection" else B17
            verified_bytes(path, artifact)
        import torch
        from . import raster

        torch.set_num_threads(CPU_THREADS)
        artifact = A17 if mode == "raster_detection" else B17
        if mode not in self._networks:
            self._networks[mode] = raster.load_model(path, mode)
        projection = "native" if native else "default"
        source_pixels = page.inference_image if page.inference_image is not None else page.original_image
        if source_pixels is None:
            source_pixels = page.image

        def tile_progress(done, total):
            report(.14 + .62 * done / total, f"CPU inference · {done} of {total} tiles")

        is_pdf = page.metadata["source_coordinate_system"] == PDF_COORDS
        telemetry = {}
        proposals, tile_count, clipped, inferred = raster.propose(
            self._networks[mode], mode, source_pixels, budget=options.limits.candidates, projection=projection,
            regions=page.regions, grid_size=page.grid_size, progress=tile_progress, limits=options.limits,
            area=tuple(estimate["analysis_raster_region_px"]) if options.region is not None else None,
            confidence=options.confidence, saturation=options.saturation, pdf_gray=is_pdf, telemetry=telemetry,
        )
        points = time.perf_counter()
        segment = mode == "raster_segmentation"
        ready = bool(gallery and (not segment or model_present(self.models.dino, DINO)))
        matches_by_id = []
        frames = []
        mapped = []
        for i, proposal in enumerate(proposals, 1):
            crop = _crop_bounds(proposal.box, page)
            mask = proposal.mask.within(crop) if ready and proposal.mask is not None else None
            if ready and (mask is None or mask.any()):
                rgb = page.crop(crop)
                view = crop_views(rgb, mask)["feathered_grayscale"] if segment else rgb
                frame, mapping = square(view)
                frames.append(frame)
                mapped.append((len(frames) - 1, mapping, None))
            else:
                mapped.append((None, None, "reference_library_not_supplied" if gallery is None
                               else "encoder_unavailable" if not ready else "empty_predicted_mask"))
            if i % 16 == 0 or i == len(proposals):
                report(.77 + .10 * i / len(proposals), f"Preparing candidate crops · {i} of {len(proposals)}")
        report(.88, "Comparing candidates with the selected reference gallery")
        index = self._index(gallery, segment) if frames else None
        features = self._encoder.embed(frames) if frames and segment else None
        patches = {}
        for i, (proposal, (index_number, mapping, skip)) in enumerate(zip(proposals, mapped, strict=True), 1):
            begin = time.perf_counter()
            matches = [] if index_number is None else index.match(
                frames[index_number], None if features is None else features[index_number])
            candidate = _candidate(i, mode, page, proposal.box, matches, REVIEW_POLICY, proposal.tile,
                                   score=proposal.score, patch=proposal.mask, gallery=gallery,
                                   elapsed=time.perf_counter() - begin, skip=skip, normalization=mapping)
            if proposal.mask is not None:
                patches[candidate["id"]] = proposal.mask
            matches_by_id.append(candidate)
            if i % 16 == 0:
                report(.90 + .09 * i / len(proposals), f"Assembling recognition results · {i} of {len(proposals)}")
        config = {"decision_policy": REVIEW_POLICY if ready else "localization_only",
                  "detector_confidence": options.confidence, "nms_iou": raster.NMS,
                  "frozen_operating_point": (options.confidence == raster.CONFIDENCE and options.saturation is None
                                             and (not is_pdf or options.dpi == 144)),
                  "model_input_pixels": ("pdf_native_gray_replicated_rgb" if is_pdf else "image_rgb"),
                  "tile_px": raster.TILE, "tile_stride_px": raster.STRIDE, "tile_count": tile_count,
                  "candidate_budget": options.limits.candidates, "candidate_budget_reached": clipped,
                  "mask_projection": projection if segment else None}
        if page.regions is not None:
            config["inferred_tile_count"] = inferred
            config["uniform_tiles_skipped"] = tile_count - inferred
        if options != DEFAULT or clipped:
            config.update(telemetry)
        provenance = {"model": artifact.id, "checkpoint_sha256": artifact.sha256, "torch": torch.__version__}
        if features is not None:
            provenance.update(encoder=DINO.id, encoder_sha256=DINO.sha256, encoder_revision=DINO_REVISION,
                              preprocessing=DINO_VIEW)
        if ready and not segment:
            provenance["preprocessing"] = "raw-crop-square112-ncc48"
        return _result(document, page, mode, "complete", gallery, config, provenance,
                       started, prepared, points, matches_by_id, patches)


def _result(document, page, mode, status, gallery, config, provenance, started, prepared, proposed, candidates,
            masks=None):
    now = time.perf_counter()
    provenance = {**provenance, "reference_gallery_sha256": gallery.sha256 if gallery else None,
                  "device": "cpu", "opencv_threads": 1}
    timings = {"wall_s": now - started, "document_s": prepared - started,
               "proposal_s": proposed - prepared, "recognition_s": now - proposed}
    crop_source = page.regions.crop if page.regions else page.crop if page.original_image is not None else None
    return AnalysisResult(document, page.metadata, mode, status, config, provenance, timings,
                          candidates, page.image, gallery, masks or {}, crop_source)


def analyze(content, *, page=1, mode="vector", references=None, models=None, native_mask=False, progress=None,
            options=DEFAULT):
    """Analyze one page and return a serializable AnalysisResult plus preview data."""
    return Engine(models).analyze(content, page=page, mode=mode, references=references,
                                  native_mask=native_mask, progress=progress, options=options)
