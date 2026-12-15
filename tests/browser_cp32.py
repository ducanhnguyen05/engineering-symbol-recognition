"""Check CP3.2 browser workflows and capture seven eligible evidence screenshots."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import re

from playwright.sync_api import expect, sync_playwright

from browser_check import download, pixels_ready, screenshot, select, sidebar
from drawing_controls import create_large_controls
from engineering_symbol_recognition.document import box_transform


APP = "http://127.0.0.1:8501"
CANVAS = ".st-key-drawing-canvas img"


def ready_preview(page, filename):
    ready = page.locator(".st-key-landing").last
    expect(ready.get_by_text(filename, exact=True)).to_be_visible(timeout=45_000)
    expect(page.get_by_test_id('stApp')).to_have_attribute('data-test-script-state', 'notRunning', timeout=45_000)
    img = ready.locator(CANVAS).last
    expect(img).to_be_visible(timeout=25_000)
    img.evaluate("img => img.decode()")
    return ready


def drag(page, bounds):
    frame = page.frame_locator('iframe[title$=".drawing_region"]')
    canvas = frame.locator("canvas#selection")
    expect(canvas).to_be_visible(timeout=25_000)
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    assert box["height"] > 150
    x0, y0, x1, y1 = bounds
    page.mouse.move(box["x"] + x0*box["width"], box["y"] + y0*box["height"])
    page.mouse.down()
    page.mouse.move(box["x"] + x1*box["width"], box["y"] + y1*box["height"], steps=12)
    page.mouse.up()
    expect(page.get_by_role("button", name="Run analysis")).to_be_enabled(timeout=25_000)
    expect(sidebar(page).get_by_text("Estimated workload", exact=False)).to_be_visible()
    return canvas


def check_run(page, exports, base, mode, settings):
    markers = page.locator('[class*="st-key-analysis_run_"]')
    expect(markers).to_have_count(0)
    page.get_by_role("button", name="Run analysis").click()
    try:
        expect(markers.last).to_be_visible(timeout=100_000)
    except AssertionError:
        print("Result unavailable:", page.get_by_test_id("stMainBlockContainer").inner_text())
        print(sidebar(page).inner_text())
        raise
    expect(markers).to_have_count(1)
    expect(page.get_by_role("button", name="Download JSON")).to_be_visible()
    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
    result = download(page, exports, base)
    assert result["mode"] == mode and result["counts"]["generated"] > 0
    assert result["counts"]["accepted"] == 0
    setup = result["configuration"]
    for key, value in settings.items():
        assert setup[key] == value, (key, setup[key], value)
    for candidate in result["candidates"]:
        source = candidate["source_bbox"]
        reconstructed = box_transform(source, result["page"]["source_to_raster"])
        assert max(abs(a - b) for a, b in zip(reconstructed, candidate["proposal_bbox_raster_px"])) < 1e-4
        if mode.startswith("raster"):
            assert candidate["detection_score"] >= setup["detector_confidence"] - 1e-7
        if result["document"]["format"] == "PDF":
            assert box_transform(source, result["page"]["source_to_native_pdf"]) == candidate["native_pdf_bbox"]
        else:
            assert candidate["native_pdf_bbox"] is None
    with (exports / f"{base}.csv").open() as stream:
        for row, candidate in zip(csv.DictReader(stream), result["candidates"], strict=True):
            assert json.loads(row["native_pdf_box_json"]) == candidate["native_pdf_bbox"]
    return result


def confidence(page, thresholds):
    slider = sidebar(page).get_by_role("slider").first
    expected = thresholds[-1]
    slider.focus()
    for _ in range(round(100*(expected-thresholds[0]))):
        slider.press("ArrowRight")
    expect(slider).to_have_attribute("aria-valuenow", str(expected))


def portfolio_screenshot(page, path):
    sidebar(page).evaluate("""root => {
        for (const element of [root, ...root.querySelectorAll('*')]) {
            if (element.scrollTop) element.scrollTop = 0;
        }
    }""")
    screenshot(page, path)


def end_screenshot(page, path, selector):
    element = page.locator(selector).last
    element.scroll_into_view_if_needed()
    pixels_ready(page)
    page.mouse.move(8, 8)
    element.screenshot(path=str(path), animations="disabled")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    inputs = output / "browser-inputs"
    exports = output / "portfolio-exports"
    shots = output / "screenshots"
    for folder in (exports, shots):
        folder.mkdir(parents=True, exist_ok=True)
    create_large_controls(inputs)
    records, requests, errors = {}, set(), []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        session = browser.new_context(viewport={"width": 1440, "height": 1250}, device_scale_factor=2,
                                      accept_downloads=True)
        page = session.new_page()
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda request: requests.add(request.url)
                if request.url.startswith(("http://", "https://")) and not request.url.startswith(APP + "/") else None)
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(APP + "/") else route.abort())
        page.goto(APP, wait_until="domcontentloaded")
        ready_preview(page, "abstract_vector.pdf")
        upload = sidebar(page).locator('input[type="file"]')
        large_png = inputs / "large-cc0-apartment.png"
        complex_pdf = inputs / "complex-cc0-apartment.pdf"
        upload.set_input_files(large_png)
        expect(page.get_by_text("exceeds the decoded-image budget", exact=False)).to_be_visible()
        expect(page.locator(CANVAS)).to_have_count(0)
        select(page, "Processing profile", "Large drawing")
        ready_preview(page, large_png.name)
        select(page, "Inference mode", "Raster detection")
        expect(sidebar(page).get_by_text("759 planned tiles", exact=False)).to_be_visible()
        expect(sidebar(page).get_by_text("No reference recognition", exact=True)).to_be_visible()
        portfolio_screenshot(page, shots / "01-large-drawing-overview.png")

        sidebar(page).get_by_text("Selected region", exact=True).click()
        drag(page, (.08, .10, .25, .37))
        confidence(page, (.05, .15))
        records["png_region"] = check_run(page, exports, "png-region", "raster_detection",
                                          {"processing_profile": "large", "detector_confidence": .15,
                                           "effective_dpi": None, "region_coverage_complete": True})
        assert records["png_region"]["configuration"]["source_region"][0] > 1000
        assert records["png_region"]["configuration"]["planned_tiles"] < 100
        assert records["png_region"]["provenance"]["reference_gallery_sha256"] is None
        sidebar(page).get_by_role("button", name="Clear selection").click()
        expect(page.get_by_role("button", name="Run analysis")).to_be_disabled()
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
        sidebar(page).get_by_role("button", name="Reset to entire page").click()
        expect(sidebar(page).get_by_text("759 planned tiles", exact=False)).to_be_visible()
        page.get_by_role("button", name="Run analysis").click()
        expect(page.get_by_role("progressbar")).to_be_visible(timeout=20_000)
        page.get_by_role("button", name="Cancel analysis").click(timeout=20_000)
        expect(page.get_by_text("Large drawing processing cancelled.", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)

        upload.set_input_files(complex_pdf)
        ready_preview(page, complex_pdf.name)
        select(page, "Inference mode", "Vector recognition")
        select(page, "Processing profile", "Standard")
        ready_preview(page, complex_pdf.name)
        page.get_by_role("button", name="Run analysis").click()
        expect(sidebar(page).get_by_text("exceeds the native vector budget", exact=False)).to_be_visible()
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
        select(page, "Processing profile", "Large drawing")
        ready_preview(page, complex_pdf.name)
        records["complex_vector"] = check_run(page, exports, "complex-vector", "vector",
                                               {"processing_profile": "large", "effective_dpi": 144})
        assert records["complex_vector"]["page"]["native_geometry"]["path_records"] > 60_000
        # These portfolio routes show a bounded region of the unchanged eligible apartment.
        select(page, "Built-in sample", "Electrical · Apartment plan")
        ready_preview(page, "innerscene-apartment.pdf")
        expect(sidebar(page).get_by_text("Innerscene electrical · review only", exact=True)).to_be_visible()
        sidebar(page).get_by_text("Selected region", exact=True).click()
        drag(page, (.03, .17, .65, .82))
        portfolio_screenshot(page, shots / "02-interactive-region-selection.png")
        select(page, "Inference mode", "Raster detection")
        select(page, "Analysis resolution", "288 DPI")
        slider = sidebar(page).get_by_role("slider").first
        existing = float(slider.get_attribute("aria-valuenow"))
        if existing < .15:
            confidence(page, (existing, .15))
        records["detailed_detection"] = check_run(page, exports, "detailed-detection", "raster_detection",
                                                  {"effective_dpi": 288, "detector_confidence": .15,
                                                   "region_coverage_complete": True})
        assert records["detailed_detection"]["configuration"]["source_region"][0] > 0
        assert records["detailed_detection"]["provenance"]["reference_gallery_sha256"] is not None
        portfolio_screenshot(page, shots / "03-detailed-raster-detection.png")
        select(page, "Inference mode", "Raster segmentation")
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
        records["detailed_segmentation"] = check_run(page, exports, "detailed-segmentation", "raster_segmentation",
                                                     {"effective_dpi": 288, "detector_confidence": .15})
        assert any(c["mask_available"] and c["matches"] for c in records["detailed_segmentation"]["candidates"])
        page.get_by_text("Show masks", exact=True).last.click()
        expect(page.get_by_text("Predicted mask", exact=True).last).to_be_visible()
        portfolio_screenshot(page, shots / "04-detailed-segmentation.png")
        inspector = page.locator(".st-key-inspector").last
        expect(inspector.get_by_text("Leading suggestion", exact=False)).to_be_visible()
        page.set_viewport_size({"width": 1440, "height": 1600})
        end_screenshot(page, shots / "05-electrical-reference-inspector.png", ".st-key-inspector")
        page.get_by_text("Coordinate table", exact=True).last.click()
        expect(page.locator(".st-key-export").last.get_by_test_id("stDataFrame")).to_be_visible()
        end_screenshot(page, shots / "06-coordinate-export.png", ".st-key-export")
        sidebar(page).get_by_text("Experimental color filter", exact=True).click()
        sidebar(page).get_by_text("Keep saturated ink", exact=True).click()
        expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
        page.get_by_text("Filtered preview", exact=True).click()
        expect(page.get_by_text("saturation filter at display scale", exact=False)).to_be_visible()
        portfolio_screenshot(page, shots / "07-configurable-inference-settings.png")
        sidebar(page).get_by_text("Numerical region coordinates", exact=True).click()
        sidebar(page).get_by_text("Use numerical coordinates", exact=True).click()
        expect(sidebar(page).get_by_role("spinbutton", name="Left")).to_be_visible()
        left = sidebar(page).get_by_role("spinbutton", name="Left")
        left.fill("120")
        left.press("Enter")
        expect(sidebar(page).get_by_text("Estimated workload", exact=False)).to_be_visible()
        assert float(left.input_value()) == 120

        other = browser.new_context()
        isolated = other.new_page()
        isolated.goto(APP, wait_until="domcontentloaded")
        ready_preview(isolated, "abstract_vector.pdf")
        expect(sidebar(isolated).get_by_text("Standard", exact=True)).to_be_visible()
        expect(isolated.get_by_role("button", name="Download JSON")).to_have_count(0)
        other.close()
        session.close()
        browser.close()

    assert not errors, errors
    assert not requests, requests
    evidence = {"checked": ["Standard versus Large selection", "large PNG rejection and recovery",
                            "large PNG overview", "interactive selection", "selected PNG native resolution",
                            "confidence control", "region clear and reset", "progress and cancellation",
                            "complex PDF Standard rejection and Large vector route", "288 DPI PDF region",
                            "detailed A17 and B17", "gallery selection and upload default", "color preview",
                            "numerical fallback", "stale result invalidation", "session isolation",
                            "JSON and CSV download and original coordinate reconstruction"],
                "external_requests": len(requests),
                "counts": {name: record["counts"] for name, record in records.items()},
                "screenshots": sorted(file.name for file in shots.glob("*.png"))}
    (output / "browser-cp32-results.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
