"""Private browser layout and keyboard checks at the review viewports."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

from playwright.sync_api import expect, sync_playwright


WIDTHS = (1280, 1440, 1920)


def choose(tab, label, value):
    tab.get_by_role("combobox", name=re.compile(label)).click()
    option = tab.get_by_role("option", name=value, exact=True)
    expect(option).to_be_visible()
    option.click()


def select_visibility(tab, key, expected):
    label = tab.locator(f".st-key-{key} [data-baseweb=select] div[value]").first
    expect(label).to_have_text(expected)
    dimensions = label.evaluate("""el => {
        const q = document.createRange();
        q.selectNodeContents(el);
        const box = el.getBoundingClientRect();
        const text = q.getBoundingClientRect();
        let ancestor = el;
        const clipped = [];
        while (ancestor && ancestor.getAttribute('data-testid') !== 'stSelectbox') {
            const bounds = ancestor.getBoundingClientRect();
            const style = getComputedStyle(ancestor);
            if (['hidden', 'clip', 'auto'].includes(style.overflowX)
                && (text.right > bounds.right + 1 || text.left < bounds.left - 1)) clipped.push(ancestor.tagName);
            ancestor = ancestor.parentElement;
        }
        return {width:box.width,text_width:text.width,clipped};
    }""")
    assert not dimensions["clipped"], (key, dimensions)
    assert dimensions["text_width"] <= dimensions["width"] + 1, (key, dimensions)
    return dimensions


def colors(tab, locator):
    return locator.evaluate("""el => {
        const foreground = getComputedStyle(el).color;
        while (el && getComputedStyle(el).backgroundColor === 'rgba(0, 0, 0, 0)') el = el.parentElement;
        return [foreground, getComputedStyle(el).backgroundColor];
    }""")


def contrast(pair):
    def linear(rgb):
        values = [int(x)/255 for x in re.findall(r"\d+", rgb)[:3]]
        srgb = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055)**2.4 for v in values]
        return sum(a * b for a, b in zip(srgb, (.2126, .7152, .0722), strict=True))
    a, b = sorted(map(linear, pair))
    return round((b + .05)/(a + .05), 2)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        for width in WIDTHS:
            tab = browser.new_page(viewport={"width": width, "height": 1000})
            tab.route("**/*", lambda route: route.continue_()
                      if route.request.url.startswith("http://127.0.0.1:") else route.abort())
            tab.goto("http://127.0.0.1:8501/", wait_until="domcontentloaded")
            run = tab.get_by_role("button", name="Run analysis")
            expect(run).to_be_visible(timeout=25000)
            a = select_visibility(tab, "sample", "Sample A · Native vector drawing")
            choose(tab, "Built-in sample", "Sample B · Raster-only drawing")
            b = select_visibility(tab, "sample", "Sample B · Raster-only drawing")
            choose(tab, "Inference mode", "Raster segmentation")
            mode = select_visibility(tab, "mode", "Raster segmentation")
            assert run.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(141, 185, 240)"
            assert tab.get_by_test_id("stSidebar").evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(233, 232, 248)"
            run.click()
            expect(tab.get_by_text("zero accepted results are expected", exact=False)).to_be_visible(timeout=40000)
            viewer = tab.locator(".st-key-viewer")
            canvas = viewer.locator(".st-key-drawing-canvas img")
            canvas.evaluate("el=>el.decode()")
            tab.wait_for_function(
                "()=>document.querySelector('.st-key-inspector img')?.naturalWidth > 0 && "
                "document.querySelector('.st-key-drawing-canvas img').clientWidth > 400"
            )
            state = tab.evaluate("""() => {
                const sidebar = document.querySelector('[data-testid=stSidebar]');
                const main = document.querySelector('[data-testid=stMainBlockContainer]');
                const viewer = document.querySelector('.st-key-viewer');
                const inspector = document.querySelector('.st-key-inspector');
                const summary = document.querySelector('.st-key-metric-uncertain [data-testid=stMetric]');
                const img = viewer.querySelector('.st-key-drawing-canvas img');
                const coords = n=>n.getBoundingClientRect().toJSON();
                return {viewport:innerWidth, document_width:document.documentElement.scrollWidth,
                        main_width:main.clientWidth, main_scroll:main.scrollWidth, sidebar:coords(sidebar),
                        viewer:coords(viewer), inspector:coords(inspector), canvas:coords(img),
                        ratio:img.naturalWidth/img.naturalHeight,
                        thumbnails:[...inspector.querySelectorAll('img')].map(e=>coords(e)),
                        peach:getComputedStyle(summary).borderTopColor};
            }""")
            assert state["document_width"] <= width + 1 and state["main_scroll"] <= state["main_width"] + 1, state
            assert state["sidebar"]["right"] <= state["viewer"]["left"] + 1, state
            assert state["viewer"]["right"] <= state["inspector"]["left"] + 1, state
            assert state["inspector"]["right"] <= width + 1, state
            assert state["canvas"]["width"] >= 500, state
            assert abs(state["canvas"]["width"]/state["canvas"]["height"] - state["ratio"]) < .015, state
            assert len(state["thumbnails"]) == 4 and min(t["width"] for t in state["thumbnails"]) >= 112, state
            assert state["peach"] == "rgb(245, 182, 158)", state

            # Start from the last sidebar options; native Tab should reach Run.
            projection = tab.get_by_test_id("stSidebar").get_by_test_id("stExpander").filter(
                has_text="Projection options"
            ).locator("summary")
            projection.focus()
            expect(projection).to_be_focused()
            tab.keyboard.press("Tab")
            expect(run).to_be_focused()
            outline = run.evaluate("""el=> {
                const s=getComputedStyle(el);
                return {width:s.outlineWidth, style:s.outlineStyle, color:s.outlineColor};
            }""")
            assert outline == {"width":"2px","style":"solid","color":"rgb(35, 84, 137)"}, outline
            button_contrast = contrast(colors(tab, run))
            assert button_contrast >= 4.5, button_contrast
            run.blur()
            header_caption = tab.get_by_text(re.compile("CPU wall time")).first
            caption_contrast = contrast(colors(tab, header_caption))
            assert caption_contrast >= 4.5, (caption_contrast, colors(tab, header_caption))
            tab.get_by_test_id("stSidebar").get_by_text("Research results", exact=True).click()
            expect(tab.get_by_role("heading", name="Generic localization")).to_be_visible()
            for value in ("32.63%", "84.04%", "36.74", "1.92", ".331", ".596", ".615", "505/2,017",
                          "516/2,017", "38.7%", "8.3%", "4,289", "896 of 1,239"):
                expect(tab.get_by_text(value, exact=True)).to_be_visible()
            study = tab.locator(".esr-study")
            layout = study.evaluate("""el=>({scroll:el.scrollWidth,width:el.clientWidth,
                widths:[...el.querySelectorAll('.esr-track span')].map(n=>n.style.width)})""")
            assert layout["scroll"] <= layout["width"] + 1
            assert layout["widths"] == ["32.63%", "84.04%", "33.1%", "59.6%", "61.5%"], layout
            report.append({"width_px":width, "sample_a":a,"sample_b":b,"raster_segmentation_label":mode,
                           "canvas_width_px":state["canvas"]["width"],
                           "inspector_width_px":state["inspector"]["width"],
                           "minimum_thumbnail_width_px":min(t["width"] for t in state["thumbnails"]),
                           "focus":outline,"primary_button_contrast":button_contrast,
                           "summary_caption_contrast":caption_contrast,"bar_widths":layout["widths"]})
            tab.close()
        browser.close()
    (args.out / "layout-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
