"""Bounded document ingress, overview rendering and source-coordinate regions."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import math

import pymupdf as fitz
import numpy as np
import cv2
from PIL import Image, UnidentifiedImageError
from PIL.JpegImagePlugin import JpegImageFile
from PIL.PngImagePlugin import PngImageFile

from .options import DEFAULT, STANDARD, InputError, InputLimitError, workload

MAX_BYTES = STANDARD.upload
MAX_PDF_PAGES = 50
MAX_PREVIEW_PIXELS = 3_000_000
MAX_PREVIEW_EDGE = 2500
MAX_REGION_PIXELS = 1152**2
PIXELS_PER_POINT = 2.0
PDF_COORDS = "pdf_crop_relative_points_xy_down"
IMAGE_COORDS = "image_file_pixels_xy_down"


def box_transform(box, matrix):
    x0, y0, x1, y1 = box
    a, b, c, d, e, f = matrix
    points = [(a * x + c * y + e, b * x + d * y + f) for x in (x0, x1) for y in (y0, y1)]
    xs, ys = zip(*points, strict=True)
    return [min(xs), min(ys), max(xs), max(ys)]


def _check_image_size(width, height, limits):
    if min(width, height) < 1 or width * height > limits.image_pixels or max(width, height) > limits.image_edge:
        raise InputLimitError(
            f"The image exceeds the decoded-image budget ({width} × {height} pixels; "
            f"maximum {limits.image_pixels // 1_000_000} megapixels and {limits.image_edge} px per edge)."
        )


def _content(source, limits=STANDARD):
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, (Path, str)):
        try:
            with Path(source).open("rb") as stream:
                data = stream.read(limits.upload + 1)
        except OSError as exc:
            raise InputError("The drawing file could not be opened.") from exc
    else:
        raise InputError("Supply PDF, PNG or JPEG bytes or a local drawing path.")
    if not data:
        raise InputError("The drawing is empty.")
    if len(data) > limits.upload:
        raise InputLimitError(f"The drawing exceeds {limits.upload // (1024**2)} MiB.")
    return data


def _pdf(data):
    doc = fitz.open(stream=data, filetype="pdf")
    if doc.needs_pass or not doc.is_pdf or not doc.page_count or doc.is_repaired:
        doc.close()
        raise InputError("Supply an unencrypted, complete PDF drawing.")
    if doc.page_count > MAX_PDF_PAGES:
        doc.close()
        raise InputLimitError("PDFs can contain at most 50 pages.")
    return doc


def open_png_jpeg(data):
    # Use the format-specific decoders so optional model dependencies cannot
    # expand the accepted formats by replacing the global Image.open hook.
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return PngImageFile(BytesIO(data))
    if data.startswith(b"\xff\xd8\xff"):
        return JpegImageFile(BytesIO(data))
    raise UnidentifiedImageError("Supply a PNG or JPEG image.")


def _image(data, limits):
    img = open_png_jpeg(data)
    try:
        _check_image_size(*img.size, limits)
        if getattr(img, "n_frames", 1) != 1:
            raise InputError("Supply a single-frame PNG or JPEG.")
    except Exception:
        img.close()
        raise
    return img


def inspect_document(source, *, options=DEFAULT):
    """Return file type, document SHA-256 and one-based page count without rendering."""
    data = _content(source, options.limits)
    try:
        if b"%PDF-" in data[:1024]:
            with _pdf(data) as doc:
                return {"format": "PDF", "page_count": doc.page_count, "sha256": sha256(data).hexdigest()}
        with _image(data, options.limits) as image:
            image.verify()
            return {"format": image.format, "page_count": 1, "sha256": sha256(data).hexdigest()}
    except (fitz.FileDataError, OSError, UnidentifiedImageError, Image.DecompressionBombError,
            SyntaxError, RuntimeError) as exc:
        raise InputError("The file could not be read as a PDF, PNG or JPEG drawing.") from exc


def _overview_scale(width, height, desired):
    # A two-pixel margin covers raster rounding at the overview boundary.
    if max(width, height) * desired <= MAX_PREVIEW_EDGE and (
        math.ceil(width * desired) * math.ceil(height * desired) <= MAX_PREVIEW_PIXELS
    ):
        return desired
    scale = min((MAX_PREVIEW_EDGE - 2) / max(width, height),
                math.sqrt(MAX_PREVIEW_PIXELS / ((width + 2) * (height + 2))),
                desired)
    if math.ceil(width * scale) * math.ceil(height * scale) > MAX_PREVIEW_PIXELS:
        # Reserve a row and a column for integer rounding at extreme page sizes.
        scale = math.sqrt((MAX_PREVIEW_PIXELS - 2 * MAX_PREVIEW_EDGE - 1) / (width * height))
    return scale


def _pixels(pixmap):
    data = np.frombuffer(pixmap.samples, np.uint8)
    shape = (pixmap.height, pixmap.width)
    return data.reshape((*shape, pixmap.n)) if pixmap.n > 1 else data.reshape(shape)


@dataclass
class PdfRegions:
    """Retained MuPDF display list with a virtual 144-DPI page pixel grid."""

    display: fitz.DisplayList
    scale: float = PIXELS_PER_POINT

    def crop(self, box, *, gray=False):
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > MAX_REGION_PIXELS:
            raise InputLimitError("A requested PDF region exceeds the 1152 × 1152 pixel region budget.")
        scale = self.scale
        clip = fitz.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale)
        pix = self.display.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip,
                                      colorspace=fitz.csGRAY if gray else fitz.csRGB, alpha=False)
        if tuple(pix.irect) != box:
            raise InputError("The selected PDF region could not be aligned to its original page pixel grid.")
        return _pixels(pix)


def filter_raster(rgb, minimum):
    """Whiten low-saturation pixels while leaving the source RGB untouched."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    filtered = rgb.copy()
    filtered[hsv[..., 1] < round(255 * minimum)] = 255
    return filtered


@dataclass
class ImageRegions:
    image: Image.Image

    def crop(self, box, *, gray=False):
        if (box[2] - box[0]) * (box[3] - box[1]) > MAX_REGION_PIXELS:
            raise InputLimitError("The requested image crop exceeds the local region budget.")
        with self.image.crop(box) as clip:
            rgb = _to_rgb(clip)
            return np.array(rgb.convert("L") if gray else rgb)


@dataclass
class DrawingPage:
    image: np.ndarray
    metadata: dict
    scene: object = None
    inference_image: np.ndarray | None = None
    regions: PdfRegions | ImageRegions | None = None
    original_image: np.ndarray | None = None

    @property
    def grid_size(self):
        return tuple(self.metadata["raster_dimensions_px"])

    def source_box(self, box):
        return box_transform(box, self.metadata["raster_to_source"])

    def native_box(self, box):
        affine = self.metadata.get("source_to_native_pdf")
        return box_transform(box, affine) if affine else None

    def crop(self, box):
        if self.regions is not None:
            return self.regions.crop(box)
        x0, y0, x1, y1 = box
        source = self.original_image if self.original_image is not None else self.image
        return source[y0:y1, x0:x1]


def _overview_metadata(metadata, img, source_to_preview, policy):
    metadata.update(preview_dimensions_px=[img.shape[1], img.shape[0]], source_to_preview=source_to_preview,
                    render_policy=policy)


def _to_rgb(img):
    if img.mode == "RGB" and "transparency" not in img.info:
        return img
    if img.mode in ("1", "L", "CMYK") and "transparency" not in img.info:
        return img.convert("RGB")
    rgba = img.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb


def _expanded_image_preview(image, width, height, scale):
    if image.mode in ("RGB", "L", "CMYK") and "transparency" not in image.info:
        factor = max(1, int(1 / scale) // 2)
        if factor == 1:
            return np.array(_to_rgb(image.resize((width, height), Image.Resampling.LANCZOS)))
        with image.reduce(factor) as reduced:
            return np.array(_to_rgb(reduced).resize((width, height), Image.Resampling.LANCZOS))

    # Composite palette and alpha ink in bounded bands. Converting the entire
    # source to premultiplied RGBA would allocate another native-sized frame.
    preview = Image.new("RGB", (width, height), "white")
    for top in range(0, height, 32):
        bottom = min(height, top + 32)
        y0 = round(top * image.height / height)
        y1 = round(bottom * image.height / height)
        with image.crop((0, y0, image.width, y1)) as band:
            preview.paste(_to_rgb(band).resize((width, bottom - top), Image.Resampling.LANCZOS), (0, top))
    return np.array(preview)


def _load_image(data, document, page, *, preview_only, options):
    img = None
    keep = False
    try:
        img = _image(data, options.limits)
        w, h = img.size
        identity = [1, 0, 0, 1, 0, 0]
        meta = {
            "page": page, "page_index": page - 1, "source_coordinate_system": IMAGE_COORDS,
            "source_dimensions": [w, h], "raster_dimensions_px": [w, h],
            "raster_to_source": identity, "source_to_raster": identity,
            "rotation_degrees": 0, "pixels_per_source_unit": 1, "vector_path_count": 0,
        }
        expanded = w * h > STANDARD.image_pixels or max(w, h) > STANDARD.image_edge
        preview_scale = _overview_scale(w, h, 1.)
        ow, oh = max(1, int(w * preview_scale)), max(1, int(h * preview_scale))
        original = None
        if expanded:
            # Pillow decodes one complete image. Keep it as the sole native
            # backing buffer and expose NumPy arrays only for individual crops.
            img.load()
            preview = _expanded_image_preview(img, ow, oh, preview_scale)
        else:
            rgb = _to_rgb(img)
            if preview_scale == 1:
                preview = np.array(rgb)
            else:
                preview = np.array(rgb.resize((ow, oh), Image.Resampling.LANCZOS))
                original = None if preview_only else np.array(rgb)
        if preview_scale != 1:
            _overview_metadata(meta, preview, [ow / w, 0, 0, oh / h, 0, 0], "original_image_pixels")
        keep = expanded and not preview_only
        return document, DrawingPage(preview, meta, regions=ImageRegions(img) if keep else None,
                                     original_image=original)
    except InputError:
        raise
    except (OSError, ValueError, SyntaxError) as exc:
        raise InputError("The image could not be decoded.") from exc
    finally:
        if img is not None and not keep:
            img.close()


def _check_embedded(images, limits):
    total = 0
    for image in images:
        pixels = image["width"] * image["height"]
        if pixels > limits.image_placement:
            raise InputLimitError(f"An embedded PDF image exceeds the {limits.image_placement // 1_000_000} megapixel decode budget.")
        total += pixels
        if total > limits.embedded_total:
            raise InputLimitError(f"The selected PDF page exceeds the combined {limits.embedded_total // 1_000_000} megapixel embedded-image budget.")


def load_page(source, page=1, *, vector=False, preview_only=False, options=DEFAULT):
    limits = options.limits
    data = _content(source, limits)
    document = inspect_document(data, options=options)
    if type(page) is not int or not 1 <= page <= document["page_count"]:
        raise InputError(f"Page must be between 1 and {document['page_count']}.")
    if document["format"] != "PDF":
        return _load_image(data, document, page, preview_only=preview_only, options=options)

    try:
        with _pdf(data) as doc:
            pdf_page = doc[page - 1]
            rotation = pdf_page.rotation
            pdf_page.set_rotation(0)
            rect = pdf_page.rect
            scale = options.dpi / 72
            if (not all(math.isfinite(v) and v > 0 for v in (rect.width, rect.height))
                    or min(rect.width, rect.height) < 1 / scale):
                raise InputError("The PDF page has invalid dimensions.")
            preview_scale = _overview_scale(rect.width, rect.height, PIXELS_PER_POINT)
            grid = (rect * fitz.Matrix(scale, scale)).irect
            estimated = None if preview_only else workload(
                {"source_dimensions": [rect.width, rect.height], "source_coordinate_system": PDF_COORDS},
                options, raster=not vector)
            if len(pdf_page.get_contents()) > limits.stream_count:
                raise InputLimitError(f"The selected PDF page contains more than {limits.stream_count} content streams.")
            images = pdf_page.get_image_info()
            _check_embedded(images, limits)
            native = list(~pdf_page.transformation_matrix)
            rgb = pdf_page.get_pixmap(matrix=fitz.Matrix(preview_scale, preview_scale), colorspace=fitz.csRGB,
                                     alpha=False, annots=False)
            image = _pixels(rgb)
            scene = inference_image = regions = None
            direct = preview_scale != scale or options.region is not None or options.saturation is not None
            if not preview_only:
                if vector:
                    from .pdf_geometry import read_scene
                    advanced = options.profile != "standard" or options.region is not None or options.saturation is not None
                    scene = read_scene(pdf_page, page, scale, render_raster=not direct, images=images,
                                       limits=limits, selected=estimated["source_region"] if advanced else None,
                                       saturation=options.saturation)
                if direct:
                    regions = PdfRegions(pdf_page.get_displaylist(annots=False), scale)
                elif not vector:
                    gray = pdf_page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY,
                                               alpha=False, annots=False)
                    inference_image = np.repeat(_pixels(gray)[..., None], 3, axis=2)
            metadata = {
                "page": page, "page_index": page - 1, "source_coordinate_system": PDF_COORDS,
                "source_dimensions": [rect.width, rect.height], "raster_dimensions_px": [grid.width, grid.height],
                "rotation_degrees": rotation, "display_rotation_degrees": 0,
                "cropbox_pt": list(pdf_page.cropbox), "mediabox_pt": list(pdf_page.mediabox),
                "source_to_native_pdf": native, "native_pdf_coordinate_system": "pdf_user_space_points_xy_up",
                "raster_dpi": scale * 72, "pixels_per_source_unit": scale,
                "source_to_raster": [scale, 0, 0, scale, -grid.x0, -grid.y0],
                "raster_to_source": [1 / scale, 0, 0, 1 / scale, grid.x0 / scale, grid.y0 / scale],
                "vector_path_count": len(scene.paths) if scene else None,
                "embedded_image_count": len(scene.image_placements) if scene else None,
            }
            if scene and scene.metrics is not None:
                metadata["native_geometry"] = scene.metrics
            if preview_only or regions:
                policy = "overview_only" if preview_only else "native_paths_and_direct_clips" if vector else "direct_pdf_tiles"
                _overview_metadata(metadata, image, [preview_scale, 0, 0, preview_scale, -rgb.x, -rgb.y], policy)
                metadata["preview_dpi"] = preview_scale * 72
            return document, DrawingPage(image, metadata, scene, inference_image, regions)
    except (fitz.FileDataError, RuntimeError, OverflowError) as exc:
        raise InputError("The selected PDF page could not be rendered.") from exc


def preview_document(source, page=1, *, options=DEFAULT):
    """Build the overview without a full-resolution analysis raster or vector scene."""
    return load_page(source, page, preview_only=True, options=options)
