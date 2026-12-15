"""Check real local uploads and capture six screenshots from the live CPU app."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import fitz
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
from browser_check import download, metric, pixels_ready, run, screenshot, select, sidebar
from drawing_controls import create_a1_control

CANVAS = ".st-key-drawing-canvas img"
LANDING_CANVAS = ".st-key-landing " + CANVAS
RESULT_CANVAS = ".st-key-workbench " + CANVAS
APARTMENT = ROOT / "samples/electrical/innerscene-apartment.pdf"
E101 = ROOT / "samples/electrical/innerscene-e101.pdf"
GALLERY = ROOT / "samples/electrical/references/registry.json"


def preview(page, filename, page_number, count, expected_image=None, exclude_images=()):
    section = page.locator(".st-key-landing").last
    expect(section.get_by_role("heading", name="Drawing preview", exact=True)).to_be_visible(timeout=25_000)
    expect(section.get_by_text(filename, exact=True)).to_be_visible()
    expect(section.get_by_text(f"Page {page_number} of {count}", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Download JSON")).to_have_count(0)
    page.wait_for_function(
        """([selector, expected, excluded]) => {
            const img = [...document.querySelectorAll(selector)].at(-1);
            const src = img?.getAttribute('src');
            return img?.complete && img.naturalWidth &&
                (!expected || src === expected) && !excluded.includes(src);
        }""",
        arg=[LANDING_CANVAS, expected_image, list(exclude_images)],
    )
    tab = page.locator(LANDING_CANVAS).last
    tab.evaluate("img => img.decode()")
    return tab.evaluate("img => [img.getAttribute('src'), img.naturalWidth, img.naturalHeight]")


def inspect_candidate(page, candidate_id, decision):
    widget = page.get_by_role("combobox", name=re.compile("Inspect candidate")).last
    widget.click()
    widget.fill(candidate_id)
    page.get_by_role("option", name=f"{candidate_id} · {decision.title()}", exact=True).click()
    expect(page.locator(".st-key-inspector .esr-inspector-label").last).to_contain_text(candidate_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    for subfolder in ("electrical-regression-screenshots", "electrical-exports", "inputs"):
        (output / subfolder).mkdir(parents=True, exist_ok=True)
    screenshots = output / "electrical-regression-screenshots"
    exports = output / "electrical-exports"
    counts = {"vector": 38, "raster_detection": 38, "raster_segmentation": 29}
    a1 = output / "inputs/authored-A1.pdf"
    create_a1_control(a1)
    with fitz.open() as multi, fitz.open(a1) as first, fitz.open(E101) as second:
        multi.insert_pdf(first)
        multi.insert_pdf(second)
        multi.save(output / "inputs/electrical-two-pages.pdf")
    invalid = output / "inputs/invalid-electrical-upload.pdf"
    invalid.write_bytes(b"Invalid PDF for the real-drawing browser check.")
    with fitz.open() as over:
        over.new_page(width=4500, height=2800)
        over.save(output / "inputs/over-analysis-limit.pdf")

    requests, errors = set(), []
    base = f"http://127.0.0.1:{args.port}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        session = browser.new_context(viewport={"width": 1440, "height": 1140}, device_scale_factor=2,
                                      accept_downloads=True)
        tab = session.new_page()
        tab.on("pageerror", lambda exc: errors.append(str(exc)))
        tab.on("request", lambda req: requests.add(req.url)
               if req.url.startswith(("http://", "https://")) and not req.url.startswith(base + "/") else None)
        tab.route("**/*", lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort())
        tab.goto(base, wait_until="domcontentloaded")
        sample_preview = preview(tab, "abstract_vector.pdf", 1, 1)
        run(tab, "Native vector drawing · Page 1", 20)
        upload = sidebar(tab).locator('input[type="file"]')

        old_analysis = tab.locator(RESULT_CANVAS).last.get_attribute("src")
        upload.set_input_files(APARTMENT)
        apartment_preview = preview(tab, APARTMENT.name, 1, 1, exclude_images=(old_analysis, sample_preview[0]))
        assert apartment_preview[0] != sample_preview[0]
        expect(sidebar(tab).get_by_text(APARTMENT.name, exact=True).last).to_be_visible()
        screenshot(tab, screenshots / "01-electrical-upload-preview.png")

        gallery = sidebar(tab).get_by_text("Reference gallery", exact=True)
        gallery.click()
        select(tab, "Reference library", "Innerscene electrical · review only")
        gallery.click()

        records = {}
        modes = (("vector", "Vector recognition", "02-electrical-native-vector.png"),
                 ("raster_detection", "Raster detection", "03-electrical-raster-detection.png"),
                 ("raster_segmentation", "Raster segmentation", "04-electrical-instance-segmentation.png"))
        for mode, name, filename in modes:
            select(tab, "Inference mode", name)
            run(tab, f"Uploaded drawing · Page 1 · {name}", counts[mode])
            expect(metric(tab, "Accepted")).to_have_text("0")
            expect(tab.get_by_text("The selected gallery has no calibrated acceptance rule", exact=False)).to_be_visible()
            if mode == "raster_segmentation":
                tab.get_by_text("Show masks", exact=True).click()
                expect(tab.get_by_role("checkbox", name="Show masks")).to_be_checked()
                expect(tab.get_by_text("Predicted mask", exact=True)).to_be_visible()
            records[mode] = download(tab, exports, mode)
            record = records[mode]
            assert record["document"]["sha256"] == sha256(APARTMENT.read_bytes()).hexdigest()
            assert record["provenance"]["reference_gallery_sha256"] == sha256(GALLERY.read_bytes()).hexdigest()
            assert record["counts"]["accepted"] == 0
            assert set(candidate["identity"] for candidate in record["candidates"]) == {None}
            assert all(candidate["native_pdf_bbox"] is not None for candidate in record["candidates"])
            assert any(candidate["matches"] for candidate in record["candidates"])
            if mode == "raster_segmentation":
                assert any(candidate["mask_available"] for candidate in record["candidates"])
            candidate_id = {"vector": "C021", "raster_detection": "C011", "raster_segmentation": "C006"}[mode]
            selected = next(c for c in record["candidates"] if c["id"] == candidate_id)
            inspect_candidate(tab, candidate_id, selected["decision"])
            screenshot(tab, screenshots / filename)

        inspect_candidate(tab, "C014", "uncertain")
        inspector = tab.locator(".st-key-inspector").last
        expect(inspector.locator(".esr-inspector-label")).to_contain_text("C014")
        expect(inspector.get_by_text("Leading suggestion · Wall light", exact=True)).to_be_visible()
        for label in ("Original crop", "Predicted mask", "Feathered grayscale", "Leading reference"):
            expect(inspector.get_by_text(label, exact=True)).to_be_visible()
        tab.set_viewport_size({"width": 1440, "height": 1650})
        pixels_ready(tab)
        inspector.screenshot(path=str(screenshots / "05-electrical-reference-inspector.png"), animations="disabled")
        tab.get_by_text("Coordinate table", exact=True).click()
        export = tab.locator(".st-key-export").last
        expect(export.get_by_test_id("stDataFrame")).to_be_visible()
        pixels_ready(tab)
        export.screenshot(path=str(screenshots / "06-electrical-coordinate-export.png"), animations="disabled")

        old_analysis = tab.locator(RESULT_CANVAS).last.get_attribute("src")
        upload.set_input_files(E101)
        other_preview = preview(tab, E101.name, 1, 1, exclude_images=(old_analysis, apartment_preview[0]))
        assert other_preview[0] != apartment_preview[0]
        sidebar(tab).get_by_role("button", name="Use built-in sample").click()
        preview(tab, "abstract_vector.pdf", 1, 1, sample_preview[0])
        sidebar(tab).get_by_role("button", name="Use uploaded document").click()
        preview(tab, E101.name, 1, 1, other_preview[0])
        select(tab, "Built-in sample", "Electrical · Apartment plan")
        preview(tab, APARTMENT.name, 1, 1, apartment_preview[0])

        upload.set_input_files(a1)
        large_preview = preview(tab, a1.name, 1, 1, exclude_images=(apartment_preview[0],))
        width, height = (2059, 1455)
        expect(tab.locator(".st-key-landing").get_by_text(f"{width} × {height} preview px", exact=False)).to_be_visible()
        assert abs(large_preview[1] / large_preview[2] - width / height) < .02
        select(tab, "Inference mode", "Vector recognition")
        run(tab, "Uploaded drawing · Page 1 · Vector recognition", 20)
        large = download(tab, exports, "large-a1-vector-upload")
        assert large["document"]["sha256"] == sha256(a1.read_bytes()).hexdigest()
        assert large["page"]["render_policy"] == "native_paths_and_direct_clips"
        assert large["page"]["raster_dpi"] == 144

        mult = output / "inputs/electrical-two-pages.pdf"
        upload.set_input_files(mult)
        preview(tab, mult.name, 1, 2, large_preview[0])
        spin = sidebar(tab).get_by_role("spinbutton", name="Page")
        spin.fill("2")
        spin.press("Enter")
        preview(tab, mult.name, 2, 2, other_preview[0])
        spin.fill("1")
        spin.press("Enter")
        preview(tab, mult.name, 1, 2, large_preview[0])

        over = output / "inputs/over-analysis-limit.pdf"
        upload.set_input_files(over)
        overview = preview(tab, over.name, 1, 1, exclude_images=(large_preview[0],))
        tab.get_by_role("button", name="Run analysis").click()
        expect(sidebar(tab).get_by_text("exceeds the 144 DPI processing budget", exact=False)).to_be_visible()
        preview(tab, over.name, 1, 1, overview[0])
        upload.set_input_files(invalid)
        expect(tab.get_by_text("Could not open the selected drawing.", exact=False)).to_be_visible(timeout=20_000)
        expect(tab.locator(CANVAS)).to_have_count(0)
        expect(tab.get_by_role("button", name="Download JSON")).to_have_count(0)
        sidebar(tab).get_by_role("button", name="Use built-in sample").click()
        preview(tab, APARTMENT.name, 1, 1, apartment_preview[0])
        expect(tab.get_by_test_id("stException")).to_have_count(0)
        session.close()
        browser.close()

    assert not errors, errors
    assert not requests, requests
    evidence = {"electrical_counts": {mode: record["counts"] for mode, record in records.items()},
                "checked": ["upload and active filename", "real decoded preview", "three CPU routes",
                            "review-only electrical policy", "paired source coordinate exports",
                            "replacement uploads", "built-in and upload round trip", "A1 inference",
                            "multi-page previews and page round trip", "analysis limit and remaining preview",
                            "invalid upload clears preview", "document recovery"],
                "external_requests": len(requests), "screenshots": sorted(p.name for p in screenshots.glob("*.png"))}
    (output / "electrical-browser-results.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
