"""Regression checks for direct PDF tiles, source reconstruction and resource guards."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import fitz
import numpy as np
from PIL import Image

from engineering_symbol_recognition import (
    Engine, InputError, InputLimitError, ModelConfig, inspect_document, preview_document,
)
from engineering_symbol_recognition.document import (
    MAX_PREVIEW_EDGE, MAX_PREVIEW_PIXELS, PdfRegions, box_transform, load_page,
)


def seam_pdf():
    with fitz.open() as pdf:
        page = pdf.new_page(width=3400, height=2430)
        page.draw_circle((288, 187), 12, color=(0, 0, 0), width=1.5)
        page.draw_circle((306, 187), 12, color=(0, 0, 0), width=1.5)
        page.set_cropbox(fitz.Rect(10, 12, 3380, 2396))
        page.set_rotation(90)
        return pdf.tobytes()


class LargeDrawingTests(TestCase):
    def test_large_vector_and_inspection_keep_source_detail(self):
        pdf = seam_pdf()
        _, preview = preview_document(pdf)
        events = []
        engine = Engine(ModelConfig())
        result = engine.analyze(pdf, progress=lambda fraction, label: events.append(fraction))
        self.assertEqual(preview.image.shape, result.image.shape)
        self.assertLessEqual(result.image.shape[0] * result.image.shape[1], MAX_PREVIEW_PIXELS)
        self.assertLessEqual(max(result.image.shape[:2]), MAX_PREVIEW_EDGE)
        self.assertEqual(result.page["raster_dimensions_px"], [6740, 4768])
        self.assertEqual(result.page["rotation_degrees"], 90)
        self.assertEqual(result.page["raster_dpi"], 144)
        self.assertEqual(result.counts["generated"], 2)
        for candidate in result.candidates:
            self.assertEqual(candidate["proposal_bbox_raster_px"],
                             box_transform(candidate["source_bbox"], result.page["source_to_raster"]))
            self.assertEqual(candidate["native_pdf_bbox"],
                             box_transform(candidate["source_bbox"], result.page["source_to_native_pdf"]))
            crop = result.views(candidate["id"])["original"]
            self.assertGreaterEqual(crop.shape[0], 48)
            self.assertLess(crop.min(), 10)
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1], 1)

    def test_overview_survives_analysis_limit(self):
        with fitz.open() as pdf:
            pdf.new_page(width=4500, height=2800)
            content = pdf.tobytes()
        _, preview = preview_document(content)
        self.assertLessEqual(preview.image.shape[0] * preview.image.shape[1], MAX_PREVIEW_PIXELS)
        with self.assertRaisesRegex(InputLimitError, "9000 × 5600 virtual pixels"):
            load_page(content, vector=True)

    def test_stream_and_region_limits(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            for _ in range(1025):
                page.draw_line((10, 10), (40, 40))
            with self.assertRaisesRegex(InputLimitError, "1024 content streams"):
                preview_document(pdf.tobytes())
        _, drawing = load_page(seam_pdf())
        with self.assertRaisesRegex(InputLimitError, "region budget"):
            drawing.regions.crop((0, 0, 1153, 1153))

    def test_image_validation_is_independent_of_global_pillow_hook(self):
        with patch.object(Image, "open", side_effect=AssertionError("Global Pillow hook used")):
            for image_format in ("PNG", "JPEG"):
                data = BytesIO()
                Image.new("RGB", (43, 61), "white").save(data, image_format)
                content = data.getvalue()
                self.assertEqual(inspect_document(content)["format"], image_format)
                self.assertEqual(preview_document(content)[1].image.shape, (61, 43, 3))
            with self.assertRaisesRegex(InputError, "could not be read"):
                inspect_document(b"Invalid upload after model initialization.")

    def test_direct_seam_tiles_align_with_full_page_pixels(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=610.7, height=430.7)
            page.draw_line((250, 40), (330, 390), color=(0, 0, 0), width=3)
            display = page.get_displaylist(annots=False)
        whole = display.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY, alpha=False)
        full = np.frombuffer(whole.samples, np.uint8).reshape((whole.height, whole.width))
        regions = PdfRegions(display)
        for box in ((0, 0, 640, 640), (512, 0, 1152, 640), (582, 222, 1222, 862)):
            x0, y0, x1, y1 = box
            with self.subTest(box=box):
                tile = regions.crop(box, gray=True)
                reference = full[y0:y1, x0:x1]
                # MuPDF can antialias the clipped diagonal differently. Require
                # the same stroke location with only small edge-coverage changes.
                delta = np.abs(tile.astype(np.int16) - reference)
                self.assertLessEqual(delta.max(), 16)
                self.assertLess(delta.mean(), .02)
                self.assertGreater((tile < 32).sum(), 100)
                self.assertLess(np.count_nonzero((tile < 32) != (reference < 32)), 30)

    def test_seam_ownership_deduplication_and_mask_offset(self):
        from engineering_symbol_recognition import raster
        from engineering_symbol_recognition.segmentation import MaskPatch

        grid = (1152, 640)

        class TestRegions:
            def crop(self, box, *, gray):
                x0, y0, x1, y1 = box
                pixels = np.full((y1-y0, x1-x0), 255, np.uint8)
                pixels[123, 576-x0] = 0
                return pixels

        # The ownership boundary is x=576. Retain the higher scored right-tile
        # proposal after removing the wrong-owner prediction and running page NMS.
        left = [((551, 100, 599, 150), .8, None), ((558, 100, 606, 150), .99, None)]
        right_mask = MaskPatch(np.ones((4, 5), dtype=bool), 64, 120)
        right = [((42, 100, 90, 150), .9, right_mask)]
        mapping = (0, 0, 640, 640, 640, 640)
        progress = []
        with patch.object(raster, "predict_batch", return_value=iter(((mapping, left), (mapping, right)))):
            proposals, count, clipped, inferred = raster.propose(
                None, "raster_segmentation", None, budget=300, regions=TestRegions(), grid_size=grid,
                progress=lambda done, total: progress.append((done, total)),
            )
        self.assertEqual((count, clipped, inferred), (2, False, 2))
        self.assertEqual(progress, [(0, 2), (2, 2)])
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].box, (554, 100, 602, 150))
        self.assertEqual(proposals[0].tile["origin_raster_px"], [512, 0])
        self.assertEqual(proposals[0].mask.encoded()["origin_raster_px"], [576, 120])
        self.assertEqual(proposals[0].mask.within((554, 100, 602, 150)).sum(), 20)
        with self.assertRaisesRegex(InputLimitError, "limit is 192"):
            raster.tile_plan(8200, 8200)
