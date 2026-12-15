"""Run against the loopback Streamlit servers with and without local models."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import re

import fitz
import psutil
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VECTOR = "Sample A · Native vector drawing"
RASTER = "Sample B · Raster-only drawing"


def select(page, label, value):
    page.get_by_role("combobox", name=re.compile(re.escape(label))).click()
    page.get_by_role("option", name=value, exact=True).click()


def sidebar(page):
    return page.get_by_test_id("stSidebar")


def metric(page, label):
    card = page.get_by_test_id("stMetric").filter(has_text=label)
    return card.get_by_test_id("stMetricValue")


def wait_ready(page):
    expect(page.get_by_role("button", name="Run analysis")).to_be_visible(timeout=25_000)


def run(page, context, count):
    markers = page.locator('[class*="st-key-analysis_run_"]')
    current = markers.first.get_attribute("class") if markers.count() else None
    serial = int(re.search(r"st-key-analysis_run_(\d+)", current)[1]) if current else None
    page.get_by_role("button", name="Run analysis").click()
    target = page.locator(f".st-key-analysis_run_{serial + 1}") if serial is not None else markers.first
    expect(target).to_be_visible(timeout=60_000)
    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning", timeout=60_000)
    expect(markers).to_have_count(1)
    expect(page.get_by_test_id("stMainBlockContainer").get_by_text(context, exact=False)).to_be_visible(timeout=60_000)
    expect(metric(page, "Candidates")).to_have_text(str(count), timeout=60_000)
    expect(page.get_by_role("button", name="Download JSON")).to_be_visible(timeout=60_000)
    page.wait_for_function(
        """() => [...document.querySelectorAll('.st-key-drawing-canvas img')]
            .some(img => img.naturalWidth > 0 && img.clientWidth > 275 && img.clientHeight > 160)"""
    )
    expect(page.get_by_test_id("stException")).to_have_count(0)


def pixels_ready(page):
    page.evaluate("""async () => {
        await document.fonts.ready
        await Promise.all([...document.images].filter(el => el.loading !== 'lazy')
                          .map(el => el.decode().catch(() => {})))
    }""")


def screenshot(page, path):
    page.get_by_role("heading", name="Engineering Symbol Recognition", exact=True).scroll_into_view_if_needed()
    pixels_ready(page)
    page.mouse.move(8, 8)
    page.screenshot(path=str(path), animations="disabled")


def download(page, folder, prefix):
    with page.expect_download(timeout=20_000) as json_event:
        page.get_by_role("button", name="Download JSON").click()
    with page.expect_download(timeout=20_000) as csv_event:
        page.get_by_role("button", name="Download CSV").click()
    json_path, csv_path = folder / f"{prefix}.json", folder / f"{prefix}.csv"
    json_event.value.save_as(json_path)
    csv_event.value.save_as(csv_path)
    document = json.loads(json_path.read_text())
    rows = list(csv.DictReader(StringIO(csv_path.read_text())))
    assert len(rows) == document["counts"]["generated"]
    assert {r["candidate_id"] for r in rows} == {c["id"] for c in document["candidates"]}
    for row, item in zip(rows, document["candidates"], strict=True):
        assert row["decision"] == item["decision"]
        assert row["document_sha256"] == document["document"]["sha256"]
        assert [float(row[f"source_{k}"]) for k in ("x0", "y0", "x1", "y1")] == item["source_bbox"]
    return document


def rss_mib(port):
    for proc in psutil.process_iter(["cmdline"]):
        argv = proc.info["cmdline"] or []
        if f"--server.port={port}" in argv and "/bin/python" in argv[0] and "streamlit" in argv:
            return round(proc.memory_info().rss / 1024**2, 1)
    return None


def make_browser_fixtures(folder):
    with fitz.open() as pdf, fitz.open(ROOT / "samples/abstract_vector.pdf") as vector:
        pdf.insert_pdf(vector)
        pdf.new_page(width=250, height=180)
        pdf.save(folder / "two-page-test.pdf")
    (folder / "invalid-test.pdf").write_bytes(b"Not a PDF; browser validation control.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models-port", type=int, default=8501)
    parser.add_argument("--no-models-port", type=int, default=8502)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    screenshots = args.out / "screenshots"
    exports = args.out / "exports"
    browser_inputs = args.out / "browser-inputs"
    for folder in (screenshots, exports, browser_inputs):
        folder.mkdir(exist_ok=True)
    make_browser_fixtures(browser_inputs)
    results, external_requests, page_errors = {}, set(), []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        results["browser"] = browser.version

        def session(port):
            context = browser.new_context(viewport={"width": 1440, "height": 1140},
                                          accept_downloads=True, device_scale_factor=2)
            tab = context.new_page()
            tab.on("pageerror", lambda exc: page_errors.append(str(exc)))
            tab.on("request", lambda req: external_requests.add(req.url)
                   if req.url.startswith(("http://", "https://")) and not req.url.startswith("http://127.0.0.1:") else None)
            tab.route("**/*", lambda route: route.continue_()
                      if route.request.url.startswith("http://127.0.0.1:") else route.abort())
            tab.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")
            wait_ready(tab)
            return context, tab

        off, page = session(args.no_models_port)
        results["server_without_models_startup_rss_mib"] = rss_mib(args.no_models_port)
        screenshot(page, screenshots / "07-initial-workspace.png")
        select(page, "Inference mode", "Raster detection")
        expect(page.get_by_role("button", name="Run analysis")).to_be_disabled()
        expect(page.get_by_text("This mode needs trusted local A17.pt.")).to_be_visible()
        select(page, "Inference mode", "Raster segmentation")
        expect(page.get_by_role("button", name="Run analysis")).to_be_disabled()
        expect(page.get_by_text("This mode needs trusted local B17.pt.")).to_be_visible()
        select(page, "Inference mode", "Vector recognition")
        run(page, "Native vector drawing · Page 1", 20)
        expect(metric(page, "Accepted")).to_have_text("13")
        results["vector_without_models"] = download(page, exports, "vector")
        screenshot(page, screenshots / "01-vector-recognition.png")
        candidate = page.get_by_role("combobox", name=re.compile("Inspect candidate"))
        before = candidate.get_attribute("aria-label")
        initial = page.get_by_test_id("stCaptionContainer").filter(has_text="CPU wall time").first.inner_text()
        candidate.click()
        page.get_by_role("option", name=re.compile("Unknown")).first.click()
        expect(page.get_by_role("combobox", name=re.compile("Selected .*Unknown.*Inspect candidate")).last).to_be_visible()
        expect(candidate).to_have_count(1)
        assert candidate.get_attribute("aria-label") != before
        expect(page.get_by_test_id("stCaptionContainer").filter(has_text="CPU wall time").first).to_have_text(initial)
        boxes = page.get_by_role("checkbox", name="Show boxes", exact=True).last
        boxes_label = page.get_by_text("Show boxes", exact=True).last
        boxes_label.click()
        expect(boxes).not_to_be_checked()
        expect(metric(page, "Candidates")).to_have_text("20")
        boxes_label.click()
        expect(boxes).to_be_checked()
        page.get_by_text("Enlarge", exact=True).last.click()
        expect(page.get_by_role("heading", name="Enlarged drawing")).to_be_visible()
        page.get_by_text("Enlarge", exact=True).last.click()
        select(page, "Built-in sample", RASTER)
        run(page, "Raster-only drawing · Page 1", 0)
        expect(page.get_by_text(re.compile("Raster processing is required"))).to_be_visible()
        uploader = sidebar(page).locator("input[type=file]")
        uploader.set_input_files(browser_inputs / "invalid-test.pdf")
        expect(page.get_by_text(re.compile("could not be read|complete PDF"))).to_be_visible()
        expect(page.locator(".st-key-drawing-canvas img")).to_have_count(0)
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
        uploader.set_input_files(browser_inputs / "two-page-test.pdf")
        expect(sidebar(page).get_by_text("PDF · 2 pages")).to_be_visible()
        select(page, "Reference library", "Abstract fixture")
        spin = sidebar(page).get_by_role("spinbutton", name="Page")
        spin.fill("2")
        spin.press("Enter")
        run(page, "Uploaded drawing · Page 2", 0)
        downloaded = download(page, exports, "blank-page-control")
        assert downloaded["page"]["page_index"] == 1
        off.close()

        on, page = session(args.models_port)
        results["server_with_models_startup_rss_mib"] = rss_mib(args.models_port)
        select(page, "Built-in sample", RASTER)
        select(page, "Inference mode", "Raster detection")
        run(page, "Raster detection ·", 27)
        results["raster_detection"] = download(page, exports, "raster-detection")
        assert not any(c["mask_available"] for c in results["raster_detection"]["candidates"])
        results["server_after_detection_rss_mib"] = rss_mib(args.models_port)
        screenshot(page, screenshots / "02-raster-detection.png")

        select(page, "Inference mode", "Raster segmentation")
        run(page, "Raster segmentation ·", 26)
        page.get_by_text("Show masks", exact=True).click()
        expect(page.get_by_role("checkbox", name="Show masks")).to_be_checked()
        expect(page.get_by_text("Predicted mask", exact=True)).to_be_visible()
        expect(page.get_by_text("Feathered grayscale", exact=True)).to_be_visible()
        evidence = page.locator(".st-key-inspector .esr-evidence").first
        for label in ("Cosine", "NCC", "Shape IoU", "Orientation"):
            expect(evidence.get_by_text(label, exact=True)).to_be_visible()
        page.get_by_text("Source coordinates and geometry", exact=True).click()
        expect(page.get_by_text(re.compile(r"xyxy \[\d+\.\d+, ")).first).to_be_visible()
        results["raster_segmentation"] = download(page, exports, "raster-segmentation")
        assert results["raster_segmentation"]["configuration"]["mask_projection"] == "default"
        assert results["raster_segmentation"]["counts"]["accepted"] == 0
        assert all(c["mask_available"] for c in results["raster_segmentation"]["candidates"])
        results["server_after_segmentation_rss_mib"] = rss_mib(args.models_port)
        screenshot(page, screenshots / "03-instance-segmentation.png")
        inspector = page.get_by_test_id("stColumn").filter(has=page.get_by_role("heading", name="Candidate inspector"))
        coordinates = inspector.get_by_text(re.compile(r"xyxy \[\d+\.\d+, ")).first
        assert "xyxy [" in coordinates.inner_text(), "The coordinate string must actually render."
        page.get_by_text("Source coordinates and geometry", exact=True).last.click()
        expect(coordinates).not_to_be_visible()
        # The close-up focuses on the four image views and reference evidence.
        page.set_viewport_size({"width": 1440, "height": 1650})
        pixels_ready(page)
        inspector.screenshot(path=str(screenshots / "04-candidate-inspector.png"), animations="disabled")
        page.set_viewport_size({"width": 1440, "height": 1140})
        page.get_by_text("Coordinate table", exact=True).click()
        coordinate_section = page.get_by_test_id("stExpander").filter(has_text="Coordinate table")
        expect(coordinate_section.get_by_test_id("stDataFrame")).to_be_visible()
        export = page.locator(".st-key-export").last
        export.scroll_into_view_if_needed()
        pixels_ready(page)
        export.screenshot(path=str(screenshots / "05-coordinates-and-export.png"), animations="disabled")
        run(page, "Raster segmentation ·", 26)
        repeat = download(page, exports, "raster-segmentation-repeat")
        original = results["raster_segmentation"]
        assert repeat["counts"] == original["counts"]
        assert [c["matches"] for c in repeat["candidates"]] == [c["matches"] for c in original["candidates"]]
        results["repeated_segmentation_wall_s"] = repeat["timings_s"]["wall_s"]
        sidebar(page).get_by_text("Projection options", exact=True).click()
        sidebar(page).get_by_text("Use native diagnostic projection", exact=True).click()
        run(page, "Raster segmentation ·", 26)
        native = download(page, exports, "native-projection-control")
        assert native["configuration"]["mask_projection"] == "native"
        assert native["candidates"][0]["mask"] != original["candidates"][0]["mask"]
        results["native_projection_checked"] = True

        other, isolated = session(args.models_port)
        expect(isolated.get_by_role("heading", name="Analysis results")).to_have_count(0)
        expect(isolated.get_by_text("awaiting analysis", exact=False)).to_be_visible()
        other.close()
        sidebar(page).get_by_text("Research results", exact=True).click()
        expect(page.get_by_role("heading", name="Electrical-domain diagnostic")).to_be_visible()
        expect(page.get_by_text(re.compile("896 of 1,239"))).to_be_visible()
        study_bottom = page.locator(".esr-study").evaluate("el => Math.ceil(el.getBoundingClientRect().bottom)")
        page.set_viewport_size({"width": 1440, "height": max(810, study_bottom + 36)})
        screenshot(page, screenshots / "06-research-results.png")
        on.close()
        browser.close()

    assert not page_errors, page_errors
    assert not external_requests, external_requests
    for name in ("vector_without_models", "raster_detection", "raster_segmentation"):
        record = results[name]
        results[name] = {"mode": record["mode"], "counts": record["counts"],
                         "timings_s": record["timings_s"], "device": record["provenance"]["device"]}
    results["passed"] = ["no-model startup", "vector", "learned model startup", "detection",
                         "segmentation", "PDF page selection", "candidate selection", "boxes and enlargement",
                         "mask display", "reference evidence", "JSON and CSV download", "missing model handling",
                         "invalid upload", "blank page", "repeat analysis", "isolated session", "research page"]
    results["external_http_requests"] = len(external_requests)
    (args.out / "browser-results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
