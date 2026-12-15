"""Check checkpoint-free interactive vector analysis and downloads."""

from argparse import ArgumentParser
from pathlib import Path
import json

from playwright.sync_api import expect, sync_playwright

from browser_check import download, select, sidebar
from browser_cp32 import drag, ready_preview


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = "http://127.0.0.1:8502"
    external = set()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1250}, accept_downloads=True)
        page.on("request", lambda req: external.add(req.url)
                if req.url.startswith(("http://", "https://")) and not req.url.startswith(base + "/") else None)
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort())
        page.goto(base, wait_until="domcontentloaded")
        ready_preview(page, "abstract_vector.pdf")
        select(page, "Inference mode", "Raster detection")
        expect(page.get_by_text("This mode needs trusted local A17.pt.")).to_be_visible()
        select(page, "Inference mode", "Raster segmentation")
        expect(page.get_by_text("This mode needs trusted local B17.pt.")).to_be_visible()
        select(page, "Inference mode", "Vector recognition")
        sidebar(page).get_by_text("Selected region", exact=True).click()
        drag(page, (.08, .08, .92, .92))
        page.get_by_role("button", name="Run analysis").click()
        expect(page.get_by_role("button", name="Download JSON")).to_be_visible(timeout=30_000)
        expect(page.get_by_text("Reference evidence", exact=True)).to_be_visible()
        result = download(page, args.out, "checkpoint-free-region")
        assert result["mode"] == "vector"
        assert result["configuration"]["processing_profile"] == "standard"
        bounds = result["configuration"]["source_region"]
        assert bounds[0] > 0 and bounds[1] > 0
        assert result["counts"]["generated"] > 0
        for item in result["candidates"]:
            x0, y0, x1, y1 = item["source_bbox"]
            assert bounds[0] <= x0 < x1 <= bounds[2]
            assert bounds[1] <= y0 < y1 <= bounds[3]
        sidebar(page).get_by_text("Research results", exact=True).click()
        expect(page.get_by_role("heading", name="Electrical-domain diagnostic")).to_be_visible()
        browser.close()
    assert not external, external
    (args.out / "no-model-roi.json").write_text(json.dumps({
        "interactive_vector_region": True, "reference_inspection": True,
        "json_and_csv": True, "research_page": True, "learned_modes_unavailable": True,
        "generated": result["counts"]["generated"], "external_requests": len(external),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
