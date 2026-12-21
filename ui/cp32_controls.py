"""Inference settings and interactive local region controls for Streamlit."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
import logging
import os

from PIL import Image, ImageDraw
import streamlit as st
from streamlit.components.v1 import declare_component

from engineering_symbol_recognition import AnalysisOptions, InputError, workload
from engineering_symbol_recognition.document import box_transform, filter_raster
from engineering_symbol_recognition.worker import WORKER_SUPPORTED, run_worker


_picker = declare_component("drawing_region", path=str(Path(__file__).parent / "region_picker"))


def large_available():
    return (WORKER_SUPPORTED and os.environ.get("ESR_ENABLE_LARGE") == "1"
            and st.get_option("server.address") in ("localhost", "127.0.0.1", "::1"))


def cancel_job():
    job = st.session_state.pop("drawing_job", None)
    if job is not None:
        job["cancel"].set()


def start_job(source, options, page, mode, models, references, native_mask, identity):
    job = {"cancel": Event(), "progress": (.0, "Starting the local CPU worker"), "identity": identity}
    st.session_state["drawing_job"] = job

    def execute():
        try:
            job["result"] = run_worker(
                source, options=options, page=page, mode=mode, models=models, references=references,
                native_mask=native_mask, cancel=job["cancel"],
                progress=lambda value, message: job.update(progress=(value, message)),
            )
        except InputError as exc:
            job["error"] = str(exc)
        except Exception:
            logging.exception("Large drawing worker failed")
            job["error"] = "The local drawing worker could not finish this analysis."

    Thread(target=execute, daemon=True, name="esr-local-drawing").start()


def clear_region(entire=False):
    st.session_state.pop("drawing_region", None)
    st.session_state["drawing_region_epoch"] = st.session_state.get("drawing_region_epoch", 0) + 1
    if entire:
        st.session_state["drawing_scope"] = "Entire page"


def _from_preview(metadata, normalized):
    width, height = metadata["preview_dimensions_px"]
    sx, _, _, sy, tx, ty = metadata["source_to_preview"]
    return ((normalized[0]*width - tx) / sx, (normalized[1]*height - ty) / sy,
            (normalized[2]*width - tx) / sx, (normalized[3]*height - ty) / sy)


def _to_preview(metadata, region):
    projected = box_transform(region, metadata.get("source_to_preview", [1, 0, 0, 1, 0, 0]))
    return projected


def _component_image(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, "JPEG", quality=89)
    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")


def picker(preview, document_identity):
    metadata = dict(preview.metadata)
    height, width = preview.image.shape[:2]
    metadata.setdefault("preview_dimensions_px", [width, height])
    metadata.setdefault("source_to_preview", [1, 0, 0, 1, 0, 0])
    current = st.session_state.get("drawing_region")
    rectangle = None
    if current is not None:
        px = _to_preview(metadata, current)
        rectangle = [value / (width if index % 2 == 0 else height) for index, value in enumerate(px)]
    epoch = st.session_state.get("drawing_region_epoch", 0)
    identity = sha256(repr(document_identity).encode()).hexdigest()[:16]
    encoded = st.session_state.get("region_component_image")
    if encoded is None or encoded[0] != identity:
        encoded = (identity, _component_image(preview.image))
        st.session_state["region_component_image"] = encoded
    data = _picker(preview=encoded[1], rectangle=rectangle, key=f"picker_{identity}_{epoch}", default=None)
    if (isinstance(data, list) and len(data) == 4
            and all(type(value) in (float, int) and 0 <= value <= 1 for value in data)):
        raw = _from_preview(metadata, data)
        sw, sh = metadata["source_dimensions"]
        selected = tuple(round(max(0., min(limit, coordinate)), 5)
                         for coordinate, limit in zip(raw, (sw, sh, sw, sh), strict=True))
        if selected != current and selected[2] > selected[0] and selected[3] > selected[1]:
            st.session_state["drawing_region"] = selected
            st.rerun()


def region_outline(image, metadata, color="#20578d"):
    region = metadata.get("selected_source_region")
    if region is None:
        return image
    x0, y0, x1, y1 = _to_preview(metadata, region)
    if isinstance(image, Image.Image):
        frame = image
    else:
        frame = Image.fromarray(image.copy())
    ImageDraw.Draw(frame).rectangle((max(0, x0), max(0, y0), min(frame.width-1, x1), min(frame.height-1, y1)),
                                   outline=color, width=max(2, round(frame.width / 550)))
    return frame


def select_options(preview, profile, mode, *, public_demo=False):
    metadata = preview.metadata
    sw, sh = metadata["source_dimensions"]
    selected = st.sidebar.radio("Processing region", ("Entire page", "Selected region"),
                                key="drawing_scope", horizontal=True) == "Selected region"
    region = None
    numerical = False
    if selected:
        actions = st.sidebar.columns(2)
        actions[0].button("Clear selection", on_click=clear_region, width="stretch")
        actions[1].button("Reset to entire page", on_click=clear_region, args=(True,), width="stretch")
        current = st.session_state.get("drawing_region")
        with st.sidebar.expander("Numerical region coordinates"):
            pdf = metadata["source_coordinate_system"].startswith("pdf")
            st.caption("PDF crop points, origin at the upper left" if pdf else "Source image pixels, origin at the upper left")
            numerical = st.checkbox("Use numerical coordinates", key="drawing_numeric_mode")
            if numerical:
                initial = current or (0., 0., float(sw), float(sh))
                epoch = st.session_state.get("drawing_region_epoch", 0)
                region = tuple(st.number_input(label, min_value=0., max_value=float(bound),
                                               value=float(value), step=1., key=f"region_{label}_{epoch}")
                               for label, bound, value in zip(("Left", "Top", "Right", "Bottom"),
                                                              (sw, sh, sw, sh), initial, strict=True))
        if not numerical:
            region = current
    raster = mode != "vector"
    confidence, dpi, saturation = .05, 144, None
    if public_demo:
        st.sidebar.caption("Analysis resolution · 144 DPI")
    elif metadata["source_coordinate_system"].startswith("pdf"):
        choices = []
        for resolution in (144, 288, 432):
            try:
                issue = workload(metadata, AnalysisOptions(profile, resolution, region=region),
                                 raster=raster, enforce=False)["issue"]
            except InputError:
                issue = "Select a valid rectangle."
            if resolution == 144 or issue is None:
                choices.append(resolution)
        dpi = st.sidebar.selectbox("Analysis resolution", choices, format_func=lambda value: f"{value} DPI",
                                   help="144 DPI is the historical default. Higher settings are experimental.")
        if dpi != 144:
            st.sidebar.caption("Experimental DPI. Accuracy at this setting is unverified.")
        if len(choices) != 3:
            st.sidebar.caption("Select a smaller area to make higher DPI available.")
    else:
        st.sidebar.caption("Analysis resolution · original image pixels")
    if raster:
        confidence = st.sidebar.slider("Detection confidence", .05, .95, .05, step=.01,
                                       help="Higher thresholds may reduce irrelevant proposals and miss real symbols.")
    if not public_demo:
        with st.sidebar.expander("Experimental color filter"):
            if st.checkbox("Keep saturated ink", key="drawing_color"):
                saturation = st.slider("Minimum saturation", .05, .95, .25, step=.05)
                st.caption("Color can occur in wiring or background geometry. Monochrome strokes may disappear.")
    settings = AnalysisOptions(profile, dpi, confidence, region, saturation)
    estimate = None
    if selected and region is None:
        st.sidebar.caption("Drag a rectangle on the preview or enter its source coordinates.")
    else:
        try:
            estimate = workload(metadata, settings, raster=raster, enforce=False)
        except InputError as exc:
            st.sidebar.warning(str(exc))
        if estimate is not None:
            w, h = estimate["analysis_dimensions_px"]
            x0, y0, x1, y1 = estimate["source_region"]
            unit = "pt" if estimate["effective_dpi"] else "source px"
            tiles = estimate["planned_tiles"]
            suffix = f" · {tiles} planned tiles" if tiles is not None else " · native PDF paths"
            st.sidebar.caption(f"Estimated workload · {w} × {h} px{suffix}")
            st.sidebar.caption(f"Area · {x1-x0:.1f} × {y1-y0:.1f} {unit}")
            if estimate["issue"]:
                st.sidebar.warning(estimate["issue"])
    return settings, selected, numerical, estimate


def filtered_preview(image, saturation):
    return filter_raster(image, saturation)
