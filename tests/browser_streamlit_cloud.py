"""Run against the default Streamlit Cloud entrypoint on loopback."""

from argparse import ArgumentParser
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from browser_check import download, select, sidebar
from browser_cp32 import drag, ready_preview


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    external = set()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1250}, accept_downloads=True)
        page.on("request", lambda req: external.add(req.url)
                if req.url.startswith(("http://", "https://")) and not req.url.startswith(base + "/") else None)
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort())
        page.goto(base, wait_until="domcontentloaded")
        ready_preview(page, "abstract_vector.pdf")
        expect(page.get_by_text("Standard profile · built-in drawings only")).to_be_visible()
        expect(page.get_by_text("Analysis resolution · 144 DPI")).to_be_visible()
        expect(page.get_by_text("Detection and segmentation require local A17 and B17 checkpoints.")).to_be_visible()
        expect(page.locator("input[type=file]")).to_have_count(0)
        expect(page.get_by_role("combobox", name="Inference mode")).to_have_count(0)
        expect(page.get_by_role("combobox", name="Processing profile")).to_have_count(0)
        expect(page.get_by_role("combobox", name="Analysis resolution")).to_have_count(0)
        expect(page.get_by_text("Experimental color filter")).to_have_count(0)
        sidebar(page).get_by_text("Model availability", exact=True).click()
        expect(page.get_by_text("Raster detection · trusted local A17.pt")).to_be_visible()
        expect(page.get_by_text("Raster segmentation · trusted local B17.pt")).to_be_visible()
        expect(page.get_by_text("Visual retrieval · official DINOv2 ViT-S/14 checkpoint")).to_be_visible()
        expect(page.get_by_role("link", name="Source code (AGPL-3.0)")).to_have_attribute("href", "/".join((
            "https://github.com", "ducanhnguyen05", "engineering-symbol-recognition", "tree", "streamlit-cloud",
        )))
        sidebar(page).get_by_text("Model availability", exact=True).click()

        sidebar(page).get_by_text("Selected region", exact=True).click()
        drag(page, (.08, .08, .92, .92))
        page.get_by_role("button", name="Run analysis").click()
        expect(page.get_by_text("Reference evidence", exact=True)).to_be_visible(timeout=30_000)
        roi = download(page, args.out, "checkpoint-free-region")
        assert roi["mode"] == "vector" and roi["counts"]["generated"] == 20
        setup = roi["configuration"]
        assert setup["processing_profile"] == "standard" and setup["effective_dpi"] == 144
        assert setup["experimental_minimum_saturation"] is None
        x0, y0, x1, y1 = setup["source_region"]
        assert x0 > 0 and y0 > 0
        for item in roi["candidates"]:
            left, top, right, bottom = item["source_bbox"]
            assert x0 <= left < right <= x1 and y0 <= top < bottom <= y1

        samples = {}
        for label, filename, prefix in (
            ("Electrical · E-101 house plan", "innerscene-e101.pdf", "e101"),
            ("Electrical · Apartment plan", "innerscene-apartment.pdf", "apartment"),
        ):
            select(page, "Built-in sample", label)
            ready_preview(page, filename)
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_role("button", name="Download JSON")).to_be_visible(timeout=45_000)
            result = download(page, args.out, prefix)
            assert result["mode"] == "vector" and result["counts"]["generated"] > 0
            assert result["counts"]["accepted"] == 0
            samples[prefix] = result["counts"]

        sidebar(page).get_by_text("Research results", exact=True).click()
        expect(page.get_by_role("heading", name="Electrical-domain diagnostic")).to_be_visible()
        page.get_by_text("Local detection and segmentation", exact=True).click()
        for caption in ("Local A17 detection on the Innerscene apartment plan",
                        "Local B17 instance segmentation on the Innerscene apartment plan"):
            image = page.get_by_test_id("stImage").filter(has_text=caption).locator("img")
            expect(image).to_be_visible()
            image.evaluate("img => img.decode()")
        expect(page.get_by_test_id("stException")).to_have_count(0)
        browser.close()

    assert not external, external
    (args.out / "cloud-browser.json").write_text(json.dumps({
        "interactive_vector_region": roi["counts"], "electrical_vector_samples": samples,
        "reference_inspection": True, "json_and_csv": True, "research_page": True,
        "local_screenshots": 2, "model_requirements": True, "limited_public_controls": True,
        "external_requests": len(external),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
