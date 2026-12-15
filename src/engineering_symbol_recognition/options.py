"""Processing profiles and workload estimates in original drawing coordinates."""

from dataclasses import dataclass
import math


class InputError(ValueError):
    """The input, selected page, or requested rendering is invalid."""


class InputLimitError(InputError):
    pass


MIB = 1024**2
TILE = 640
STRIDE = 512
RESOLUTIONS = (144, 288, 432)


@dataclass(frozen=True)
class Profile:
    name: str
    upload: int
    image_pixels: int
    image_edge: int
    pdf_pixels: int
    pdf_edge: int
    path_records: int
    primitives: int
    image_placement: int
    embedded_total: int
    candidates: int
    intermediate: int
    mask_bytes: int
    tiles: int
    seconds: int
    stream_count: int
    scratch: int
    memory: int


STANDARD = Profile("standard", 20*MIB, 28_000_000, 8200, 48_000_000, 8200, 60_000, 240_000,
                   36_000_000, 48_000_000, 300, 4096, 96*MIB, 192, 120, 1024, 0, 0)
LARGE = Profile("large", 40*MIB, 250_000_000, 20_000, 250_000_000, 23_000, 150_000, 480_000,
                50_000_000, 96_000_000, 300, 8192, 128*MIB, 1024, 180, 2048, 448*MIB, 10*1024*MIB)
PROFILES = {profile.name: profile for profile in (STANDARD, LARGE)}


@dataclass(frozen=True)
class AnalysisOptions:
    profile: str = "standard"
    dpi: int = 144
    confidence: float = .05
    region: tuple[float, float, float, float] | None = None
    saturation: float | None = None

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise InputError("Select the Standard or Large drawing profile.")
        if self.dpi not in RESOLUTIONS:
            raise InputError("Select 144, 288 or 432 DPI for PDF analysis.")
        if not .05 <= self.confidence <= .95:
            raise InputError("Detection confidence must be between .05 and .95.")
        if self.saturation is not None and not .05 <= self.saturation <= .95:
            raise InputError("Minimum color saturation must be between .05 and .95.")
        if self.region is not None:
            region = tuple(self.region)
            if len(region) != 4 or not all(math.isfinite(value) for value in region):
                raise InputError("Select a rectangle with four finite source coordinates.")
            object.__setattr__(self, "region", region)

    @property
    def limits(self):
        return PROFILES[self.profile]


DEFAULT = AnalysisOptions()


def tile_axis_size(length):
    return 1 + (max(0, length - TILE) + STRIDE - 1) // STRIDE


def workload(metadata, options=DEFAULT, *, raster=True, enforce=True):
    """Estimate work on a clipped source rectangle, keeping the global grid unchanged."""
    w, h = metadata["source_dimensions"]
    pdf = metadata["source_coordinate_system"] == "pdf_crop_relative_points_xy_down"
    scale = options.dpi / 72 if pdf else 1
    whole_w, whole_h = (math.ceil(w * scale - .001), math.ceil(h * scale - .001))
    region = options.region or (0, 0, w, h)
    x0, y0, x1, y1 = region
    clipped = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise InputError("The selected rectangle must intersect the drawing and have positive dimensions.")
    grid_box = (math.floor(clipped[0] * scale), math.floor(clipped[1] * scale),
                min(whole_w, math.ceil(clipped[2] * scale)), min(whole_h, math.ceil(clipped[3] * scale)))
    gw, gh = grid_box[2] - grid_box[0], grid_box[3] - grid_box[1]
    if min(gw, gh) < 1:
        raise InputError("The selected rectangle must cover at least one analysis pixel.")
    tiles = tile_axis_size(gw) * tile_axis_size(gh)
    limit = options.limits
    issue = None
    if pdf and (gw * gh > limit.pdf_pixels or max(gw, gh) > limit.pdf_edge):
        issue = (f"The selected PDF page exceeds the {options.dpi} DPI processing budget "
                 f"({gw} × {gh} virtual pixels; maximum {limit.pdf_pixels // 1_000_000} megapixels "
                 f"and {limit.pdf_edge} px per edge). Select a smaller region or lower DPI.")
    elif raster and tiles > limit.tiles:
        issue = (f"The selected area requires {tiles} tiles; the {limit.name} profile limit is {limit.tiles}. "
                 "Select a smaller region or lower the PDF DPI.")
    if enforce and issue:
        raise InputLimitError(issue)
    return {"source_region": list(clipped), "analysis_raster_region_px": list(grid_box),
            "analysis_dimensions_px": [gw, gh], "source_grid_dimensions_px": [whole_w, whole_h],
            "planned_tiles": tiles if raster else None, "effective_dpi": options.dpi if pdf else None,
            "pixels_per_source_unit": scale, "issue": issue}
