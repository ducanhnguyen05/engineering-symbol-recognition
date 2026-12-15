"""Tests for CP3.2 source regions, configurable inference and worker guarantees."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest import skipUnless
from unittest.mock import patch

import fitz
import numpy as np
from PIL import Image

from engineering_symbol_recognition import (
    AnalysisOptions, Engine, InputError, InputLimitError, ModelConfig, preview_document, workload,
)
from engineering_symbol_recognition.document import PDF_COORDS, load_page
from engineering_symbol_recognition.options import LARGE
from engineering_symbol_recognition.worker import WORKER_SUPPORTED, _SLOTS, run_worker


def small_drawing():
    with fitz.open() as pdf:
        page = pdf.new_page(width=200, height=150)
        page.draw_circle((95, 85), 11, color=(1, 0, 0), width=1.5)
        page.draw_circle((135, 85), 11, color=(.5, .5, .5), width=1.5)
        page.set_cropbox(fitz.Rect(20, 30, 180, 130))
        page.set_rotation(90)
        return pdf.tobytes()


class RegionTests(unittest.TestCase):
    def test_selected_pdf_keeps_crop_relative_and_native_points(self):
        pdf = small_drawing()
        options = AnalysisOptions("standard", 288, region=(60, 35, 91, 67))
        result = Engine(ModelConfig()).analyze(pdf, options=options)
        self.assertEqual(result.page["rotation_degrees"], 90)
        self.assertEqual(result.page["source_to_preview"], [2., 0, 0, 2., 0, 0])
        self.assertEqual(result.configuration["analysis_raster_region_px"], [240, 140, 364, 268])
        self.assertEqual(result.counts["generated"], 1)
        candidate = result.candidates[0]
        self.assertAlmostEqual(candidate["source_bbox"][0], 63.25)
        self.assertAlmostEqual(candidate["native_pdf_bbox"][0], 83.25)
        self.assertAlmostEqual(candidate["native_pdf_bbox"][1], 53.25)
        self.assertEqual(candidate["proposal_bbox_raster_px"][0], 253)
        self.assertEqual(result.views(candidate["id"])["original"].shape[:2], (94, 94))

    def test_workload_rectangle_clips_and_high_dpi_is_guarded(self):
        page = {"source_dimensions": [2383.92, 1683.84], "source_coordinate_system": PDF_COORDS}
        whole = workload(page)
        self.assertEqual(whole["planned_tiles"], 70)
        with self.assertRaisesRegex(InputLimitError, "432 DPI processing budget"):
            workload(page, AnalysisOptions(dpi=432))
        region = workload(page, AnalysisOptions(dpi=432, region=(-5, 200, 300, 500)))
        self.assertEqual(region["source_region"], [0, 200, 300, 500])
        self.assertEqual(region["analysis_raster_region_px"], [0, 1200, 1800, 3000])
        self.assertEqual(region["planned_tiles"], 16)
        with self.assertRaisesRegex(InputError, "positive dimensions"):
            workload(page, AnalysisOptions(region=(20, 30, 10, 5)))

    def test_large_png_full_and_region_tile_estimates(self):
        page = {"source_dimensions": [16555, 11694], "source_coordinate_system": "image_file_pixels_xy_down"}
        full = workload(page, AnalysisOptions(profile="large"))
        self.assertEqual(full["planned_tiles"], 759)
        self.assertIsNone(full["effective_dpi"])
        with self.assertRaisesRegex(InputLimitError, "759 tiles"):
            workload(page)
        region = workload(page, AnalysisOptions(profile="large", region=(5150, 3000, 9650, 7250)))
        self.assertEqual(region["planned_tiles"], 81)

    def test_raster_threshold_and_global_region_mask(self):
        from engineering_symbol_recognition import raster
        from engineering_symbol_recognition.segmentation import MaskPatch

        rgb = np.zeros((900, 1600, 3), dtype=np.uint8)
        local_patch = MaskPatch(np.ones((4, 5), bool), 64, 120)
        mapping = (0, 0, 640, 640, 640, 640)
        telemetry = {}
        predictions = iter(((mapping, [((558, 100, 606, 150), .8, None)]),
                            (mapping, [((42, 100, 90, 150), .9, local_patch)])))
        with patch.object(raster, "predict_batch", return_value=predictions) as predict:
            result, planned, clipped, inferred = raster.propose(
                None, "raster_segmentation", rgb, budget=300, area=(300, 230, 1452, 870),
                confidence=.25, limits=replace(LARGE, tiles=2), telemetry=telemetry,
            )
        self.assertEqual(predict.call_args.kwargs["confidence"], .25)
        self.assertEqual((planned, clipped, inferred), (2, False, 2))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].box, (854, 330, 902, 380))
        self.assertEqual(result[0].mask.encoded()["origin_raster_px"], [876, 350])
        self.assertTrue(telemetry["region_coverage_complete"])

    def test_experimental_native_color_filter_and_original_crop(self):
        pdf = small_drawing()
        engine = Engine(ModelConfig())
        initial = engine.analyze(pdf)
        selected = engine.analyze(pdf, options=AnalysisOptions(saturation=.25))
        self.assertEqual(initial.counts["generated"], 2)
        self.assertEqual(selected.counts["generated"], 1)
        rgb = selected.views(selected.candidates[0]["id"])["original"]
        self.assertTrue(np.any((rgb[..., 0] > 200) & (rgb[..., 1] < 60)))

    def test_large_profile_single_native_backing_and_preview(self):
        # A long narrow control exercises the large-image backing strategy
        # without requiring a 194 MP allocation in every unit test run.
        data = BytesIO()
        Image.new("RGB", (8500, 14), (3, 10, 20)).save(data, format="PNG")
        raw = data.getvalue()
        with self.assertRaisesRegex(InputLimitError, "8200 px"):
            preview_document(raw)
        options = AnalysisOptions(profile="large")
        _, preview = preview_document(raw, options=options)
        self.assertIsNone(preview.regions)
        self.assertLessEqual(preview.image.shape[1], 2500)
        _, drawing = load_page(raw, options=options)
        self.assertIsNone(drawing.original_image)
        self.assertEqual(drawing.crop((8300, 3, 8400, 10)).shape, (7, 100, 3))
        self.assertEqual(drawing.crop((8300, 3, 8301, 4))[0, 0].tolist(), [3, 10, 20])
        for mode, value in (("RGBA", (30, 70, 0, 0)), ("P", 0)):
            transparent = BytesIO()
            image = Image.new(mode, (8500, 14), value)
            if mode == "P":
                image.info["transparency"] = 0
            image.save(transparent, format="PNG")
            self.assertTrue(np.all(preview_document(transparent.getvalue(), options=options)[1].image == 255))



@skipUnless(WORKER_SUPPORTED, "The bounded worker requires Linux.")
class WorkerTests(unittest.TestCase):
    def test_hard_timeout_cancellation_concurrency_and_cleanup(self):
        options = AnalysisOptions(profile="large")
        with tempfile.TemporaryDirectory() as folder:
            scratch = Path(folder)
            start = time.monotonic()
            with self.assertRaisesRegex(InputLimitError, "hard"):
                run_worker(small_drawing(), options=options, scratch=scratch, timeout=.02)
            self.assertLess(time.monotonic() - start, 3)
            cancel = Event()
            cancel.set()
            with self.assertRaisesRegex(InputError, "cancelled"):
                run_worker(small_drawing(), options=options, scratch=scratch, cancel=cancel)
            self.assertTrue(_SLOTS.acquire(blocking=False))
            try:
                with self.assertRaisesRegex(InputLimitError, "Another Large"):
                    run_worker(small_drawing(), options=options, scratch=scratch)
            finally:
                _SLOTS.release()
            _, preview = run_worker(small_drawing(), options=options, scratch=scratch)
            self.assertLessEqual(preview.image.shape[1], 2500)
            result = run_worker(small_drawing(), options=options, scratch=scratch, mode="vector")
            self.assertGreater(result.configuration["worker_peak_rss_mib"], 0)
            self.assertEqual(result.counts["generated"], 2)
            self.assertTrue(result.views(result.candidates[0]["id"])["original"].size)
            self.assertEqual(list(scratch.iterdir()), [])
