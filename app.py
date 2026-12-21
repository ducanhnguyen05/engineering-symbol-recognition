"""Streamlit interface for the checkpoint-free demo and local application."""

from argparse import ArgumentParser
from collections import Counter
from html import escape
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

ROOT = Path(__file__).resolve().parent
# Community Cloud installs dependencies, then executes this file from the checkout.
SOURCE_DIR = str(ROOT / "src")
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

from engineering_symbol_recognition import (
    AnalysisOptions, Engine, InputError, ModelConfig, ModelIntegrityError, ModelUnavailableError,
    ReferenceLibraryError, inspect_document, load_gallery, preview_document,
)

from engineering_symbol_recognition.worker import WorkerBusy, run_worker
from ui.cp32_controls import (
    cancel_job, clear_region, filtered_preview, large_available, picker, region_outline, select_options, start_job,
)

SAMPLES = {
    "Sample A · Native vector drawing": "abstract_vector.pdf",
    "Sample B · Raster-only drawing": "abstract_raster_only.pdf",
    "Electrical · E-101 house plan": "electrical/innerscene-e101.pdf",
}
if (ROOT / "samples/electrical/innerscene-apartment.pdf").exists():
    SAMPLES["Electrical · Apartment plan"] = "electrical/innerscene-apartment.pdf"
PUBLIC_SAMPLES = {label: filename for label, filename in SAMPLES.items() if filename != "abstract_raster_only.pdf"}
SOURCE_URL = "https://github.com/ducanhnguyen05/engineering-symbol-recognition/tree/streamlit-cloud"
ABSTRACT_GALLERY = "Abstract fixture"
NO_GALLERY = "No reference recognition"
ELECTRICAL_GALLERY = "Innerscene electrical · review only"
MODE_NAMES = {
    "vector": "Vector recognition",
    "raster_detection": "Raster detection",
    "raster_segmentation": "Raster segmentation",
}
DECISION_NAMES = {
    "accepted": "Accepted", "uncertain": "Uncertain", "unknown": "Unknown", "not_evaluated": "Not evaluated",
}
OVERLAYS = {
    # Box ink, label fill and a non-color decision marker.
    "accepted": ((32, 87, 141), "#8DB9F0", "A"),
    "uncertain": ((131, 56, 37), "#F5B69E", "?"),
    "unknown": ((82, 91, 116), "#E9E8F8", "U"),
    "not_evaluated": ((58, 68, 96), "#F7F7FC", "–"),
}
REASONS = {
    "verified_reference_geometry": "The fixture rule found a strong geometric match with enough separation.",
    "insufficient_reference_evidence": "The candidate has weak or conflicting shape evidence.",
    "competing_graphical_families": "The leading graphical families scored too closely.",
    "overlap_with_stronger_vector_candidate": "A stronger proposal already covers this location.",
    "review_only_uncalibrated_gallery": "This gallery has no calibrated acceptance rule for the selected mode.",
    "no_compatible_reference": "The gallery returned no compatible reference.",
    "empty_predicted_mask": "The instance mask contains no foreground in the crop.",
    "encoder_unavailable": "Visual retrieval needs the local DINOv2 checkpoint.",
    "reference_library_not_supplied": "No reference library was configured.",
}

os.environ["YOLO_OFFLINE"] = "true"
st.set_page_config(page_title="Engineering Symbol Recognition", page_icon=None, layout="wide")
st.html(ROOT / "ui.css")


@st.cache_resource(show_spinner=False)
def engine_for(model_dir):
    return Engine(ModelConfig.from_directory(model_dir))


@st.cache_resource(show_spinner=False)
def builtin_gallery(name):
    path = gallery_path(name)
    return load_gallery(path) if path is not None else None


def gallery_path(name):
    if name == ABSTRACT_GALLERY:
        return ROOT / "samples/references/registry.json"
    if name == ELECTRICAL_GALLERY:
        return ROOT / "samples/electrical/references/registry.json"
    if name == NO_GALLERY:
        return None
    raise ReferenceLibraryError("Select an available reference library.")



def _overlay_affine(page):
    overview = page.get("source_to_preview")
    if overview is None:
        return 1, 1, 0, 0
    ax, _, _, ay, tx, ty = page["raster_to_source"]
    bx, _, _, by, ux, uy = overview
    return ax * bx, ay * by, tx * bx + ux, ty * by + uy


def _mask_overlay(pixels, patch, transform, color):
    sx, sy, dx, dy = transform
    h, w = patch.pixels.shape
    x0 = max(0, int(np.floor(patch.x * sx + dx)))
    y0 = max(0, int(np.floor(patch.y * sy + dy)))
    x1 = min(pixels.shape[1], int(np.ceil((patch.x + w) * sx + dx)))
    y1 = min(pixels.shape[0], int(np.ceil((patch.y + h) * sy + dy)))
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.floor((np.arange(x0, x1) + .5 - dx) / sx).astype(int) - patch.x
    ys = np.floor((np.arange(y0, y1) + .5 - dy) / sy).astype(int) - patch.y
    valid = (ys[:, None] >= 0) & (ys[:, None] < h) & (xs >= 0) & (xs < w)
    selected = valid & patch.pixels[np.clip(ys, 0, h - 1)[:, None], np.clip(xs, 0, w - 1)]
    local = pixels[y0:y1, x0:x1]
    local[selected] = (.72 * local[selected] + .28 * color).astype(np.uint8)

def drawing_overlay(result, *, boxes, masks, selected):
    original = result.image
    if not boxes and not masks:
        return region_outline(original, result.page)
    pixels = original.copy()
    transform = _overlay_affine(result.page)
    sx, sy, dx, dy = transform
    if masks:
        for record in result.candidates:
            patch = result.masks.get(record["id"])
            if patch is None or patch.pixels.size == 0:
                continue
            color = np.asarray(OVERLAYS[record["decision"]][0], dtype=np.float32)
            _mask_overlay(pixels, patch, transform, color)
    if not boxes:
        return region_outline(pixels, result.page)

    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    label_size = max(11, min(32, round(w / 75)))
    line_width = max(1, round(w / 575))
    font = ImageFont.load_default(size=label_size)
    ranked = sorted(result.candidates,
                    key=lambda c: (c["id"] == selected, c["decision"] == "accepted"))
    labels = []
    for record in ranked:
        left_px, top_px, right_px, bottom_px = record["proposal_bbox_raster_px"]
        x0, y0, x1, y1 = (round(left_px * sx + dx), round(top_px * sy + dy),
                          round(right_px * sx + dx), round(bottom_px * sy + dy))
        color, fill, mark = OVERLAYS[record["decision"]]
        box = (x0, y0, min(w - 1, x1), min(h - 1, y1))
        focus = record["id"] == selected
        if focus:
            halo = (max(0, x0 - 4), max(0, y0 - 4), min(w - 1, x1 + 4), min(h - 1, y1 + 4))
            draw.rectangle(halo, outline="white", width=line_width + 3)
        draw.rectangle(box, outline=color, width=line_width + (2 if focus else 0))
        text = f"{record['id'][1:]} {mark}"
        text_w = round(draw.textlength(text, font=font))
        left = max(0, min(x0, w - text_w - 8))
        label_height = label_size + 3
        top = max(0, min(y0 - label_height - 1, h - label_height))
        right = left + text_w + 7
        original_top = top
        for offset in (0, -1, 1, -2, 2):
            trial = max(0, min(original_top + offset * (label_height + 2), h - label_height))
            if all(right < l or left > r or trial + label_height < t or trial > b
                   for (l, t, r, b), *_ in labels):
                top = trial
                break
        labels.append(((left, top, right, top + label_height), text, fill, color, original_top))
    for (left, top, right, bottom), text, fill, color, original_top in labels:
        if top != original_top:
            draw.line((left + 3, original_top + label_size, left + 3, top + label_size),
                      fill=color, width=line_width)
        draw.rounded_rectangle((left, top, right, bottom), radius=3, fill=fill, outline=color)
        draw.text((left + 3, top), text, fill="#202638", font=font)
    return region_outline(image, result.page)


def preview_thumbnail(data, *, edge=180, mask=False):
    image = Image.fromarray(data).convert("RGB")
    scale = (edge - 24) / max(image.size)
    size = tuple(max(1, round(value * scale)) for value in image.size)
    image = image.resize(size, Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
    card = Image.new("RGB", (edge, edge), "white")
    card.paste(image, ((edge - image.width) // 2, (edge - image.height) // 2))
    ImageDraw.Draw(card).rounded_rectangle((0, 0, edge - 1, edge - 1), radius=8, outline="#DDE1EC")
    return card


def _bars(rows, label):
    content = "".join(
        f'<div class="esr-bar"><div class="esr-bar-label"><span>{name}</span><strong>{value}</strong></div>'
        f'<div class="esr-track" aria-hidden="true"><span class="{tone}" style="width:{width}%"></span></div></div>'
        for name, value, width, tone in rows
    )
    return f'<div role="group" aria-label="{label}">{content}</div>'


def _numbers(values):
    return '<dl class="esr-numbers">' + "".join(
        f'<div class="esr-number"><dt><strong>{value}</strong></dt><dd><small>{label}</small></dd></div>'
        for value, label in values
    ) + '</dl>'


def research_page(*, public_demo=False):
    st.header("Research results")
    st.caption("Historical BIM-2 benchmarks on frozen datasets and models")
    recall = _bars((
        ("Classical", "32.63%", 32.63, "lavender"),
        ("Learned segmentation", "84.04%", 84.04, "blue"),
    ), "Recall, zero to 100 percent")
    masks = _bars((
        ("Classical", ".331", 33.1, "lavender"),
        ("Default learned projection", ".596", 59.6, "blue"),
        ("Native learned projection", ".615", 61.5, "peach"),
    ), "Mask IoU, zero to one")
    st.html(f"""
        <div class="esr-study">
          <article>
            <h3>Generic localization</h3>
            <p class="esr-context">Historical ELINA benchmark · IoU .50 · recall</p>
            {recall}
            <h4>False candidates per scene</h4>
            {_numbers((("36.74", "Classical"), ("1.92", "Learned segmentation")))}
          </article>
          <article>
            <h3>Foreground isolation</h3>
            <p class="esr-context">Mean mask IoU on the same matched boxes</p>
            {masks}
          </article>
          <article>
            <h3>Visual recognition</h3>
            <p class="esr-context">First-ranked matches in the historical 400-ID gallery</p>
            {_numbers((("505/2,017", "Phase 15 MobileNetV3"), ("516/2,017", "Phase 16 DINOv2")))}
            <p>The paired difference remains uncertain.</p>
          </article>
          <article>
            <h3>Selective recognition</h3>
            <p class="esr-context">Historical Phase 15 fixed-gallery hybrid</p>
            {_numbers((("12", "True positives"), ("19", "False positives"), ("132", "False negatives"),
                       ("38.7%", "Precision"), ("8.3%", "Recall")))}
          </article>
          <article>
            <h3>Electrical-domain diagnostic</h3>
            <p class="esr-context">IPVBA-ELEC development diagnostic · supplied symbol locations</p>
            {_numbers((("51", "Unique drawings"), ("4,289", "Publisher polygons"), ("19", "Publisher labels")))}
            <p><strong>896 of 1,239</strong> publisher labels ranked first with the symbol locations supplied.</p>
          </article>
          <article class="esr-limits">
            <h3>Limitations</h3>
            <ul>
              <li>Low accepted recognition coverage.</li>
              <li>Fine-mark and alignment failures.</li>
              <li>Incomplete electrical-domain validation.</li>
              <li>Independent Finnish installation validation pending.</li>
            </ul>
          </article>
        </div>
    """)
    if public_demo:
        with st.expander("Local detection and segmentation"):
            detection, segmentation = st.columns(2)
            detection.image(str(ROOT / "docs/images/detailed-raster-detection.png"),
                            caption="Local A17 detection on the Innerscene apartment plan", width="stretch")
            segmentation.image(str(ROOT / "docs/images/detailed-segmentation.png"),
                               caption="Local B17 instance segmentation on the Innerscene apartment plan", width="stretch")


def _source(kind):
    _invalidate()
    clear_region(entire=True)
    st.session_state["source_kind"] = kind


def _clear_result():
    for key in ("analysis", "analysis_name", "analysis_filename", "analysis_gallery", "analysis_error"):
        st.session_state.pop(key, None)


def _invalidate():
    _clear_result()
    cancel_job()


def _commit(result, name, filename, gallery, settings):
    if settings.region is not None:
        result.page["selected_source_region"] = result.configuration["source_region"]
    st.session_state["analysis"] = result
    st.session_state["analysis_name"] = name
    st.session_state["analysis_filename"] = filename
    st.session_state["analysis_gallery"] = gallery
    st.session_state["run_serial"] = st.session_state.get("run_serial", 0) + 1


@st.fragment(run_every=.35)
def _active_job():
    job = st.session_state.get("drawing_job")
    if job is None:
        return
    if "result" in job or "error" in job:
        st.session_state.pop("drawing_job", None)
        signature, name, filename, gallery, settings = job["identity"]
        if signature == st.session_state.get("analysis_signature"):
            if "result" in job:
                _commit(job["result"], name, filename, gallery, settings)
            else:
                st.session_state["analysis_error"] = job["error"]
        st.rerun()
    value, message = job["progress"]
    st.progress(value, text=message)
    if st.button("Cancel analysis", key="cancel_large_analysis"):
        cancel_job()
        st.session_state["analysis_error"] = "Large drawing processing cancelled."
        st.rerun()


def sidebar(engine, *, public_demo):
    st.sidebar.subheader("Document")
    profile = "standard"
    if public_demo:
        st.sidebar.caption("Standard profile · built-in drawings only")
    else:
        profiles = {"Standard": "standard"}
        if large_available():
            profiles["Large drawing"] = "large"
        profile = profiles[st.sidebar.selectbox("Processing profile", list(profiles))]
    preview_options = AnalysisOptions(profile)
    samples = PUBLIC_SAMPLES if public_demo else SAMPLES
    sample = st.sidebar.selectbox("Built-in sample", samples.keys(), key="sample",
                                  on_change=_source, args=("sample",))
    uploaded = None
    if not public_demo:
        uploaded = st.sidebar.file_uploader("Upload PDF, PNG or JPEG", type=["pdf", "png", "jpg", "jpeg"],
                                             help="The app processes drawing files locally.",
                                             on_change=_source, args=("upload",), key="drawing_upload")
    use_upload = uploaded is not None and st.session_state.get("source_kind", "upload") == "upload"
    if uploaded is not None:
        next_kind = "sample" if use_upload else "upload"
        button = "Use built-in sample" if use_upload else "Use uploaded document"
        st.sidebar.button(button, on_click=_source, args=(next_kind,), width="stretch")
    source = uploaded.getvalue() if use_upload else (ROOT / "samples" / samples[sample]).read_bytes()
    filename = uploaded.name if use_upload else samples[sample].rsplit("/", 1)[-1]
    name = "Uploaded drawing" if use_upload else sample
    if use_upload:
        st.sidebar.text(filename)
    try:
        info = inspect_document(source, options=preview_options)
    except InputError as exc:
        _invalidate()
        clear_region(entire=True)
        st.session_state.pop("drawing_preview", None)
        st.error(f"Could not open the selected drawing. {exc}")
        st.text(filename)
        return None
    page = st.sidebar.number_input("Page", min_value=1, max_value=info["page_count"], step=1,
                                   key=f"page_number_{info['sha256']}")
    identity = (info["sha256"], page, filename, use_upload, profile)
    cached = st.session_state.get("drawing_preview")
    if cached is None or cached[0] != identity:
        _invalidate()
        clear_region(entire=True)
        st.session_state.pop("drawing_preview", None)
        st.session_state.pop("region_component_image", None)
        try:
            with st.spinner("Rendering the selected page preview…"):
                if profile == "large":
                    _, preview = run_worker(source, page=page, options=preview_options, wait_for_slot=6)
                else:
                    _, preview = preview_document(source, page)
        except WorkerBusy as exc:
            st.warning(str(exc))
            st.button("Retry preview", key="retry_drawing_preview")
            st.text(filename)
            preview = None
        except InputError as exc:
            st.error(f"Could not preview page {page}. {exc}")
            st.text(filename)
            preview = None
        if preview is not None:
            st.session_state["drawing_preview"] = (identity, preview)
    else:
        preview = cached[1]

    st.sidebar.subheader("Inference")
    if public_demo:
        mode = "vector"
        st.sidebar.caption("Vector recognition")
        st.sidebar.caption("Detection and segmentation require local A17 and B17 checkpoints.")
    else:
        chosen_name = st.sidebar.selectbox("Inference mode", list(MODE_NAMES.values()), key="mode")
        mode = next(key for key, name_in_ui in MODE_NAMES.items() if name_in_ui == chosen_name)
    status = engine.availability()
    disabled = preview is None or not status[mode]["available"] or (mode == "vector" and info["format"] != "PDF")
    st.sidebar.caption(f"{info['format']} · {info['page_count']} page{'s' if info['page_count'] != 1 else ''}")
    if not status[mode]["available"] or (mode == "vector" and info["format"] != "PDF"):
        message = ("Vector mode requires a PDF with drawing paths. Select a raster mode for uploaded images."
                   if mode == "vector" else f"This mode needs {status[mode]['requirement']}.")
        st.sidebar.warning(message)
    elif mode == "raster_segmentation" and not status["visual_retrieval"]["available"]:
        st.sidebar.info("Masks are available. Reference retrieval needs the local DINOv2 checkpoint.")
    galleries = [ABSTRACT_GALLERY, ELECTRICAL_GALLERY, NO_GALLERY]
    if not gallery_path(ELECTRICAL_GALLERY).is_file():
        galleries.remove(ELECTRICAL_GALLERY)
    default = (NO_GALLERY if use_upload else
               ELECTRICAL_GALLERY if samples[sample].startswith("electrical/") and ELECTRICAL_GALLERY in galleries else
               ABSTRACT_GALLERY)
    gallery_name = st.sidebar.selectbox("Reference library", galleries, index=galleries.index(default),
                                        key=f"gallery_{info['sha256']}_{use_upload}")
    if use_upload and gallery_name == ABSTRACT_GALLERY:
        st.sidebar.warning("Abstract fixture references are for diagnostic shapes. Their labels may be irrelevant to this upload.")
    if preview is None:
        settings, selected, numerical, estimate = preview_options, False, False, None
    else:
        settings, selected, numerical, estimate = select_options(preview, profile, mode, public_demo=public_demo)
    st.sidebar.subheader("Advanced options")
    with st.sidebar.expander("Model availability"):
        st.write("Vector geometry · available for PDFs")
        for key in ("raster_detection", "raster_segmentation", "visual_retrieval"):
            label = MODE_NAMES.get(key, "Visual retrieval")
            availability = "local file found" if status[key]["available"] else status[key]["requirement"]
            st.write(f"{label} · {availability}")
    with st.sidebar.expander("Reference gallery"):
        st.caption("Electrical suggestions are review-only. With no references, the app returns generic proposals.")
    projection = False
    if mode == "raster_segmentation":
        with st.sidebar.expander("Projection options"):
            projection = st.checkbox("Use native diagnostic projection", key="native_projection")
    signature = (identity, mode, gallery_name, projection, settings, selected)
    if st.session_state.get("analysis_signature") != signature:
        _invalidate()
        st.session_state["analysis_signature"] = signature
    running = "drawing_job" in st.session_state
    if st.sidebar.button("Run analysis", type="primary", width="stretch", key="run",
                         disabled=disabled or running or (selected and estimate is None)):
        _clear_result()
        result_filename = filename if use_upload else None
        if profile == "large":
            start_job(source, settings, page, mode, engine.models, gallery_path(gallery_name), projection,
                      (signature, name, result_filename, gallery_name, settings))
            st.rerun()
        progress = st.sidebar.progress(0., text="Preparing analysis")
        try:
            result = engine.analyze(source, page=page, mode=mode, references=builtin_gallery(gallery_name),
                                    native_mask=projection, options=settings,
                                    progress=lambda fraction, message: progress.progress(fraction, text=message))
        except (InputError, ModelUnavailableError, ModelIntegrityError, ReferenceLibraryError) as exc:
            st.sidebar.error(str(exc))
        else:
            _commit(result, name, result_filename, gallery_name, settings)
        finally:
            progress.empty()
    return (preview, filename, info, page, identity, settings, selected, numerical) if preview is not None else None


def _evidence_grid(item):
    values = []
    if item["visual_cosine"] is not None:
        values.append(("Cosine", f'{item["visual_cosine"]:.3f}', f'visual rank {item["visual_rank"]}'))
    values.extend((
        ("NCC", f'{item["ncc"]:.3f}', ""),
        ("Shape IoU", f'{item["shape_iou"]:.3f}', ""),
        ("Orientation", f'{item["geometry_angle_ccw"]}°', ""),
    ))
    entries = "".join(
        f'<div><span>{label}</span> <strong>{value}</strong>' + (f' <span>· {note}</span>' if note else "") + "</div>"
        for label, value, note in values
    )
    st.html(f'<div class="esr-evidence">{entries}</div>')


def inspector(result, candidate):
    if candidate is None:
        st.caption("Candidates will appear here after analysis.")
        return

    decision = candidate["decision"]
    st.html(
        '<div class="esr-inspector-label">'
        f'<strong>{escape(candidate["id"])}</strong>'
        f'<span class="esr-status {decision}">{DECISION_NAMES[decision]}</span></div>'
    )
    st.caption(REASONS.get(candidate["reason"], candidate["reason"]))
    if candidate["detection_score"] is not None:
        st.caption(f"Generic detection score · {candidate['detection_score']:.3f}")

    view = result.views(candidate["id"])
    panels = [("Original crop", view["original"], False)]
    if "binary_mask" in view:
        panels.extend((
            ("Predicted mask", view["binary_mask"], True),
            ("Feathered grayscale", view["feathered_grayscale"], False),
        ))
    matches = candidate["matches"]
    if matches:
        reference = result.gallery.by_id(matches[0]["reference_id"]).image
        panels.append(("Leading reference", reference, False))
    for start in range(0, len(panels), 2):
        for column, (label, data, mask) in zip(st.columns(2, gap="small"), panels[start:start + 2]):
            column.image(preview_thumbnail(data, mask=mask), caption=label, width="stretch")

    if matches:
        st.markdown("**Reference evidence**")
        if candidate["identity"]:
            st.write(f"Accepted reference · {candidate['identity']['name']}")
        else:
            st.write(f"Leading suggestion · {matches[0]['reference_name']}")
        _evidence_grid(matches[0])
        st.caption("Cosine, NCC and shape IoU are raw, uncalibrated similarity scores.")
        if len(matches) > 1:
            with st.expander(f"Other reference matches ({len(matches) - 1})"):
                for item in matches[1:]:
                    st.markdown(f"**{item['reference_name']}**")
                    _evidence_grid(item)
        if candidate["geometry_margin"] is not None:
            st.caption(f"NCC margin · {candidate['geometry_margin']:.3f}")
    else:
        st.caption("Reference evidence is unavailable for this candidate.")

    with st.expander("Source coordinates and geometry"):
        unit = "PDF points in the unrotated crop frame" if result.document["format"] == "PDF" else "Image pixels"
        st.caption(unit)
        st.html('<div class="esr-coordinate">xyxy [' + ", ".join(f"{v:.2f}" for v in candidate["source_bbox"]) + "]</div>")
        if candidate["native_pdf_bbox"] is not None:
            st.caption("Native PDF user-space points")
            st.html('<div class="esr-coordinate">xyxy [' + ", ".join(f"{v:.2f}" for v in candidate["native_pdf_bbox"]) + "]</div>")


def export_panel(result):
    with st.container(key="export"):
        st.subheader("Export results")
        links = st.columns(2, gap="small")
        links[0].download_button("Download JSON", result.to_json(), "symbol-recognition.json",
                                 "application/json", on_click="ignore", width="stretch")
        links[1].download_button("Download CSV", result.to_csv(), "symbol-recognition.csv",
                                 "text/csv", on_click="ignore", width="stretch")
        if result.candidates:
            with st.expander("Coordinate table"):
                st.caption(result.page["source_coordinate_system"].replace("_", " "))
                st.dataframe(
                    [{"Candidate": c["id"], "Decision": DECISION_NAMES[c["decision"]],
                      **dict(zip(("x0", "y0", "x1", "y1"), (round(v, 2) for v in c["source_bbox"]), strict=True))}
                     for c in result.candidates], hide_index=True, width="stretch", height=230,
                )
        if result.counts["accepted_by_reference"]:
            identities = Counter(c["identity"]["name"] for c in result.candidates if c["identity"])
            with st.expander("Accepted by enrolled reference"):
                st.dataframe([{"Reference": name, "Outputs": n} for name, n in sorted(identities.items())],
                             hide_index=True, width="stretch")
                st.caption("Graphical model outputs. Electrical quantities require independent verification.")


def result_panel(result, source_name):
    counts = result.counts
    with st.container(key="summary", gap="small"):
        st.subheader("Analysis results")
        st.caption(f"{source_name} · Page {result.page['page']} · {MODE_NAMES[result.mode]} · "
                   f"{result.timings_s['wall_s']:.3f} s CPU wall time")
        filename = st.session_state.get("analysis_filename")
        if filename:
            st.text(filename)
        if "preview_dimensions_px" in result.page:
            view_w, view_h = result.page["preview_dimensions_px"]
            dpi = result.page.get("raster_dpi")
            detail = f" · {dpi:.0f} DPI analysis grid" if dpi else " · original pixels for analysis"
            tiles = result.configuration.get("tile_count")
            st.caption(f"Overview {view_w} × {view_h} px{detail}" + (f" · {tiles} tiles" if tiles else ""))
        config = result.configuration
        active_profile = "Large drawing" if config.get("processing_profile") == "large" else "Standard"
        st.caption(f"{active_profile} profile · {st.session_state['analysis_gallery']}")
        threshold = config.get("detector_confidence")
        if threshold is not None:
            st.caption(f"Detection confidence ≥ {threshold:.2f} · generic symbol proposals")
        dimensions = config.get("analysis_dimensions_px")
        if dimensions:
            work_w, work_h = dimensions
            st.caption(f"Analyzed grid · {work_w} × {work_h} px")
        if "processed_tiles" in config:
            st.caption(f"{config['processed_tiles']} processed · {config['skipped_uniform_tiles']} uniform · "
                       f"{config['skipped_unprocessed_tiles']} unprocessed · {config['planned_tiles']} planned tiles")
            if config["region_coverage_complete"]:
                st.caption("The tile pass covered the complete selected area.")
        fields = (("generated", "Candidates"), ("accepted", "Accepted"),
                  ("uncertain", "Uncertain"), ("unknown", "Unknown"))
        for col, (field, label) in zip(st.columns(4, gap="small"), fields, strict=True):
            with col.container(key=f"metric-{field}"):
                st.metric(label, counts[field])
        if result.configuration["decision_policy"] == "uncalibrated-review-only":
            st.html('<div class="esr-review"><strong>Review only.</strong> The selected gallery has no '
                    'calibrated acceptance rule for this mode, so zero accepted results are expected.</div>')
    if counts["not_evaluated"]:
        st.caption(f"{counts['not_evaluated']} candidates have no reference decision.")
    if result.status in ("no_vector_paths", "vector_input_required"):
        st.info("This page supplies no usable native vector paths. Raster processing is required to search for symbols.")
    elif not result.candidates:
        st.info("The selected mode produced zero candidates on this page.")
    if result.configuration.get("candidate_budget_reached"):
        config = result.configuration
        detail = " and ".join(config.get("truncation_reasons", ()))
        discarded = config.get("intermediate_candidates_discarded", 0)
        beyond = config.get("candidates_beyond_output_cap", 0)
        suffix = f" {discarded} intermediate proposals discarded and {beyond} beyond the final cap." if detail else ""
        st.warning("The analysis reached its bounded candidate budget." + suffix)

    serial = st.session_state["run_serial"]
    records = {c["id"]: c for c in result.candidates}
    enlarged = st.session_state.get(f"enlarge_{serial}", False)
    with st.container(key="workbench", gap="small"):
        if enlarged:
            drawing = st.container(key="viewer-expanded")
            details = st.container(key="inspector")
        else:
            left, right = st.columns([2.35, 1], gap="medium")
            drawing = left.container(key="viewer")
            details = right.container(key="inspector")
        with details:
            st.subheader("Candidate inspector")
            candidate_id = None
            if records:
                def evidence_order(key):
                    record = records[key]
                    rank = ("accepted", "uncertain", "unknown", "not_evaluated").index(record["decision"])
                    ncc = record["matches"][0]["ncc"] if record["matches"] else -1
                    return rank, -ncc

                first = min(records, key=evidence_order)
                candidate_id = st.selectbox("Inspect candidate", list(records), index=list(records).index(first),
                                            format_func=lambda key: f"{key} · {DECISION_NAMES[records[key]['decision']]}",
                                            key=f"candidate_{serial}")
        with drawing:
            st.subheader("Enlarged drawing" if enlarged else "Drawing")
            with st.container(key="viewer-toolbar"):
                options = st.columns(3, gap="small")
                boxes = options[0].checkbox("Show boxes", value=True, key=f"boxes_{serial}")
                masks = options[1].checkbox("Show masks", value=False, disabled=not bool(result.masks), key=f"masks_{serial}")
                options[2].toggle("Enlarge", value=False, key=f"enlarge_{serial}")
            with st.container(key="drawing-canvas"):
                st.image(drawing_overlay(result, boxes=boxes, masks=masks, selected=candidate_id), width="stretch")
            if boxes:
                st.html('<div class="esr-legend"><span><small>A</small> Accepted</span>'
                        '<span><small>?</small> Uncertain</span><span><small>U</small> Unknown</span>'
                        '<span><small>—</small> No decision</span></div>')
            if result.masks:
                st.caption(f"Instance masks · {result.configuration['mask_projection']} fractional-box projection")
            export_panel(result)
        with details:
            inspector(result, records.get(candidate_id))


def main(*, public_demo=True):
    st.html("""
        <header class="esr-header">
          <div>
            <h1>Engineering Symbol Recognition</h1>
            <p>Hybrid computer vision research prototype</p>
          </div>
          <span class="esr-version">v0.1 · research prototype</span>
        </header>
    """)
    section = st.sidebar.radio("Workspace", ["Analysis", "Research results"], key="section")
    if public_demo:
        st.sidebar.markdown(f"[Source code (AGPL-3.0)]({SOURCE_URL})")
    if section == "Research results":
        research_page(public_demo=public_demo)
        return
    engine = engine_for(None if public_demo else os.environ.get("ESR_MODEL_DIR"))
    active = sidebar(engine, public_demo=public_demo)
    if "analysis" in st.session_state:
        with st.container(key=f"analysis_run_{st.session_state['run_serial']}"):
            result_panel(st.session_state["analysis"], st.session_state["analysis_name"])
    elif active is not None:
        preview, filename, info, page, identity, settings, selected, numerical = active
        error = st.session_state.get("analysis_error")
        if error:
            st.error(error)
        if "drawing_job" in st.session_state:
            _active_job()
        with st.container(key="landing"):
            st.subheader("Drawing preview")
            st.text(filename)
            h, w = preview.image.shape[:2]
            st.caption(f"Page {page} of {info['page_count']} · {w} × {h} preview px · awaiting analysis")
            with st.container(key="drawing-canvas"):
                if selected and not numerical:
                    picker(preview, identity)
                else:
                    meta = {**preview.metadata, "selected_source_region": settings.region}
                    st.image(region_outline(preview.image, meta), width="stretch")
            if settings.saturation is not None:
                with st.expander("Filtered preview"):
                    st.image(filtered_preview(preview.image, settings.saturation), width="stretch")
                    st.caption("The overview shows the saturation filter at display scale.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Enable the trusted local workflow.")
    main(public_demo=not parser.parse_args().local)
