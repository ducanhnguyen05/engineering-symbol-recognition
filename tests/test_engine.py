from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest

import fitz
import numpy as np
from PIL import Image

from engineering_symbol_recognition import (
    Engine, InputError, InputLimitError, ModelConfig, ModelIntegrityError, ModelUnavailableError,
    ReferenceLibraryError, inspect_document, load_gallery,
)
from engineering_symbol_recognition.document import box_transform, load_page
from engineering_symbol_recognition.recognition import REVIEW_POLICY, VECTOR_POLICY, decision

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
GALLERY = SAMPLES / "references/registry.json"


def pdf_bytes(rotation=0, crop=False, pages=1):
    with fitz.open() as pdf:
        page = pdf.new_page(width=200, height=150)
        page.draw_rect((50, 50, 75, 65), fill=(0, 0, 0))
        if crop:
            page.set_cropbox(fitz.Rect(20, 30, 160, 119))
        page.set_rotation(rotation)
        for _ in range(pages - 1):
            pdf.new_page(width=80, height=80)
        return pdf.tobytes()


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(ModelConfig())

    def test_authored_vector_and_exports(self):
        result = self.engine.analyze(SAMPLES / "abstract_vector.pdf", references=GALLERY)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.counts["generated"], 20)
        self.assertEqual(result.counts["accepted"], 13)
        self.assertEqual(result.counts["uncertain"], 5)
        self.assertEqual(result.counts["unknown"], 2)
        truth = json.loads((SAMPLES / "ground_truth.json").read_text())["pages"][0]["annotations"]
        self.assertEqual(len(truth), 14)
        accepted = Counter(c["identity"]["id"] for c in result.candidates if c["identity"])
        self.assertEqual(set(accepted), {"abstract_fork", "abstract_loop", "abstract_step", "abstract_marked_box"})
        self.assertTrue(all(c["identity"]["electrical_meaning"] is None for c in result.candidates if c["identity"]))
        parsed = json.loads(result.to_json())
        rows = list(csv.DictReader(StringIO(result.to_csv())))
        self.assertEqual(len(rows), len(parsed["candidates"]))
        self.assertEqual(rows[0]["candidate_id"], parsed["candidates"][0]["id"])
        self.assertEqual(float(rows[0]["source_x0"]), parsed["candidates"][0]["source_bbox"][0])
        self.assertEqual(parsed["page"]["source_coordinate_system"], "pdf_crop_relative_points_xy_down")
        self.assertEqual(parsed["configuration"]["decision_policy"], VECTOR_POLICY)

    def test_image_only_page_needs_raster(self):
        result = self.engine.analyze(SAMPLES / "abstract_raster_only.pdf", references=GALLERY)
        self.assertEqual("no_vector_paths", result.status)
        self.assertEqual(0, result.counts["generated"])
        self.assertEqual([], list(csv.DictReader(StringIO(result.to_csv()))))

    def test_rotation_crop_and_affine_round_trip(self):
        _, drawing = load_page(pdf_bytes(90, True), vector=True)
        self.assertEqual(90, drawing.metadata["rotation_degrees"])
        self.assertEqual([280, 178], drawing.metadata["raster_dimensions_px"])
        expected = [30, 20, 55, 35]
        raster = box_transform(expected, drawing.metadata["source_to_raster"])
        self.assertEqual(expected, drawing.source_box(raster))
        self.assertEqual([50, 85, 75, 100], drawing.native_box(expected))

    def test_multpage_and_blank(self):
        content = pdf_bytes(pages=2)
        self.assertEqual(2, inspect_document(content)["page_count"])
        second = self.engine.analyze(content, page=2)
        self.assertEqual(1, second.page["page_index"])
        self.assertEqual(0, second.counts["generated"])
        self.assertEqual("no_vector_paths", second.status)
        with self.assertRaises(InputError):
            self.engine.analyze(content, page=3)

    def test_png_jpeg_and_blank(self):
        for kind in ("PNG", "JPEG"):
            with self.subTest(kind=kind):
                encoded = BytesIO()
                Image.new("RGB", (43, 61), "white").save(encoded, kind)
                meta, page = load_page(encoded.getvalue())
                self.assertEqual(kind, meta["format"])
                self.assertEqual([43, 61], page.metadata["source_dimensions"])
                self.assertEqual([1, 2, 20, 30], page.source_box([1, 2, 20, 30]))
                self.assertEqual("vector_input_required", self.engine.analyze(encoded.getvalue()).status)

    def test_input_validation(self):
        for sample in (b"", b"not a drawing", b"%PDF-1.6 broken", b"\x89PNG\r\n\x1a\ncorrupt"):
            with self.subTest(sample=sample), self.assertRaises(InputError):
                self.engine.analyze(sample)
        with self.assertRaises(InputLimitError):
            self.engine.analyze(b"a" * (20 * 1024**2 + 1))
        with self.assertRaises(InputLimitError):
            self.engine.analyze(pdf_bytes(pages=51))
        with fitz.open() as pdf:
            pdf.new_page(width=4000, height=4000)
            with self.assertRaises(InputLimitError):
                self.engine.analyze(pdf.tobytes())
        with fitz.open() as pdf:
            pdf.new_page()
            with self.assertRaises(InputError):
                self.engine.analyze(pdf.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret"))

    def test_open_stroke_group_fallback(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=100, height=100)
            page.draw_line((20, 20), (35, 20))
            page.draw_line((35, 20), (35, 32))
            result = self.engine.analyze(pdf.tobytes())
        self.assertEqual(1, result.counts["generated"])
        self.assertEqual("compact_open_stroke_group", result.candidates[0]["proposal_evidence"]["rule"])
        self.assertEqual("not_evaluated", result.candidates[0]["decision"])

    def test_missing_and_invalid_model(self):
        self.assertFalse(self.engine.availability()["raster_detection"]["available"])
        with self.assertRaises(ModelUnavailableError):
            self.engine.analyze(SAMPLES / "abstract_raster_only.pdf", mode="raster_detection")
        with self.assertRaises(ModelUnavailableError):
            self.engine.analyze(SAMPLES / "abstract_raster_only.pdf", mode="raster_segmentation")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "A17.pt")
            path.write_bytes(b"not a model")
            engine = Engine(ModelConfig(a17=path))
            with self.assertRaises(ModelIntegrityError):
                engine.analyze(SAMPLES / "abstract_raster_only.pdf", mode="raster_detection")
        self.assertEqual(13, self.engine.analyze(SAMPLES / "abstract_vector.pdf", references=GALLERY).counts["accepted"])

    def test_reference_validation_and_decisions(self):
        gallery = load_gallery(GALLERY)
        self.assertEqual(4, len(gallery.references))
        self.assertEqual(sha256(GALLERY.read_bytes()).hexdigest(), gallery.sha256)
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp, "bad.json")
            registry.write_text('{"schema_version":1,"references":[{"image":"../bad.png","sha256":"fake"}]}')
            with self.assertRaises(ReferenceLibraryError):
                load_gallery(registry)
        match = {"ncc": .9, "shape_iou": .95}
        self.assertEqual("accepted", decision([match], VECTOR_POLICY)[0])
        self.assertEqual("uncertain", decision([match, match], VECTOR_POLICY)[0])
        self.assertEqual("uncertain", decision([match], REVIEW_POLICY)[0])
        self.assertEqual("unknown", decision([{"ncc": .12, "shape_iou": .25}], VECTOR_POLICY)[0])


class LearnedTests(unittest.TestCase):
    def test_letterbox_and_tile_reconstruction(self):
        from engineering_symbol_recognition.raster import letterbox, restore_box, tiles

        image = np.zeros((720, 941, 3), dtype=np.uint8)
        out, mapping = letterbox(image)
        self.assertEqual((640, 640, 3), out.shape)
        x, y, w, h = mapping[:4]
        self.assertEqual((0, 0, 941, 720), restore_box((x, y, x + w, y + h), mapping))
        plans = [plan for _, plan in tiles(image)]
        for col, row in ((0, 0), (940, 719), (512, 512), (639, 639)):
            self.assertEqual(1, sum(left <= col < right and top <= row < bottom
                                    for _, _, left, top, right, bottom in plans))

    def test_fractional_mask_pixel_rule(self):
        import torch
        from engineering_symbol_recognition.segmentation import fractional_crop

        mask = torch.ones((1, 4, 4))
        restored = fractional_crop(mask, torch.tensor([[.6, .6, 2.2, 2.2]])).numpy()[0]
        self.assertTrue(np.all(restored[1:3, 1:3]))
        self.assertEqual(4, int(restored.sum()))

    def test_live_authored_learned_modes_if_provisioned(self):
        engine = Engine()
        available = engine.availability()
        if not all(available[m]["available"] for m in ("raster_detection", "raster_segmentation", "visual_retrieval")):
            self.skipTest("Run with ESR_MODEL_DIR pointing to verified A17, B17 and DINOv2 for live integration.")
        path = SAMPLES / "abstract_raster_only.pdf"
        a = engine.analyze(path, mode="raster_detection", references=GALLERY)
        b = engine.analyze(path, mode="raster_segmentation", references=GALLERY)
        self.assertEqual(27, a.counts["generated"])
        self.assertEqual(26, b.counts["generated"])
        self.assertFalse(any(c["mask_available"] for c in a.candidates))
        self.assertTrue(all(c["mask_available"] for c in b.candidates))
        self.assertEqual("default", b.configuration["mask_projection"])
        self.assertIsNotNone(b.provenance["encoder_sha256"])
        candidate = next(c for c in b.candidates if c["matches"])
        self.assertIsNotNone(candidate["matches"][0]["visual_cosine"])
        self.assertIsNotNone(candidate["matches"][0]["visual_rank"])
        self.assertFalse(any(c["identity"] for c in b.candidates))
        views = b.views(candidate["id"])
        self.assertEqual({"binary_mask", "original", "masked_grayscale", "feathered_grayscale"}, set(views))
        self.assertGreater(np.count_nonzero(views["binary_mask"]), 0)
        repeat = engine.analyze(path, mode="raster_segmentation", references=GALLERY)
        self.assertEqual([c["matches"] for c in b.candidates], [c["matches"] for c in repeat.candidates])
