#!/usr/bin/env python3
"""Check archived-map appearance controls without changing its scientific data."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def idle(page):
    page.evaluate("window.HistoricalMap.whenIdle()")


def traces(page):
    return page.evaluate("""() => document.querySelector('#historical-map').contentDocument
        .querySelector('.js-plotly-plot').data.map(trace => ({name: trace.name,
        visible: trace.visible, opacity: trace.opacity, marker: trace.marker, line: trace.line}))""")


def run_checks(page, base, screenshots):
    page.goto(base + "historical.html")
    page.wait_for_function("window.HistoricalMap?.getState().ready", timeout=120000)
    idle(page)
    groups = page.evaluate("window.HistoricalMap.getState().groups")
    assert {layer: len(indices) for layer, indices in groups.items()} == {"context": 4, "markers": 4, "links": 3}
    assert not page.locator("#historical-appearance").evaluate("node => node.open")
    page.locator("#historical-appearance summary").click()
    initial = traces(page)
    assert {initial[i]["name"] for i in groups["context"]} == {"medulla", "lobula", "lobula plate", "unknown"}
    assert all(initial[i]["marker"]["opacity"] == 0.55 for i in groups["context"])
    assert all(initial[i]["marker"]["size"] == 1.5 for i in groups["context"])
    assert initial[groups["markers"][0]]["marker"]["size"] == 3.9
    assert all(initial[i]["marker"]["size"] == 5.2 for i in groups["markers"][1:])
    assert all(initial[i]["opacity"] == 0.55 for i in groups["links"])
    assert all(initial[i]["line"]["color"].startswith("rgb(") for i in groups["links"])
    # Retain references to every coordinate and hover-data array. Appearance
    # edits must leave those arrays, trace identities, and marker roles intact.
    page.evaluate("""() => {
      const plot = document.querySelector('#historical-map').contentDocument.querySelector('.js-plotly-plot');
      window.originalMapData = plot.data.map(trace => ({name: trace.name, x: trace.x, y: trace.y,
        z: trace.z, text: trace.text, customdata: trace.customdata, symbol: trace.marker?.symbol}));
    }""")
    for layer, color in [("context", "#254f74"), ("markers", "#ad2870"), ("links", "#183e49")]:
        page.locator(f"#historical-{layer}-color").evaluate(
            "(node, color) => {node.value = color; node.dispatchEvent(new Event('input', {bubbles:true}));}", color)
        idle(page)
        assert page.input_value(f"#historical-{layer}-mode") == "custom"
        current = traces(page)
        for index in groups[layer]:
            assert current[index]["line" if layer == "links" else "marker"]["color"] == color
        page.locator(f"#historical-{layer}-opacity").fill("35")
        page.locator(f"#historical-{layer}-size").fill("2" if layer == "context" else "100")
        idle(page)
        current = traces(page)
        for index in groups[layer]:
            assert (current[index]["opacity"] if layer == "links" else current[index]["marker"]["opacity"]) == 0.35
            if layer == "context":
                assert current[index]["marker"]["size"] == 2
        page.select_option(f"#historical-{layer}-mode", "original")
        idle(page)
        current = traces(page)
        for index in groups[layer]:
            assert current[index]["line" if layer == "links" else "marker"]["color"] == initial[index]["line" if layer == "links" else "marker"]["color"]
        page.uncheck(f"#historical-{layer}-visible")
        idle(page)
        assert all(traces(page)[index]["visible"] is False for index in groups[layer])
    page.click("#historical-show-all")
    idle(page)
    assert all(trace["visible"] is True for trace in traces(page))
    page.click("#historical-reset")
    idle(page)
    assert traces(page) == initial
    assert page.evaluate("""() => document.querySelector('#historical-map').contentDocument
      .querySelector('.js-plotly-plot').data.every((trace, i) => {
        const original = window.originalMapData[i];
        return ['name','x','y','z','text','customdata'].every(key => trace[key] === original[key])
          && trace.marker?.symbol === original.symbol;
      })""")
    for width in [1440, 720, 390]:
        page.set_viewport_size({"width": width, "height": 1000})
        page.wait_for_function("""() => {
          const frame = document.querySelector('#historical-map');
          const plot = frame.contentDocument.querySelector('.js-plotly-plot');
          return Math.abs(plot._fullLayout.width - (frame.clientWidth - 2)) < 2;
        }""")
        idle(page)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        for selector in ["#historical-map", "#historical-context-mode", "#historical-context-color",
                         "#historical-markers-size", "#historical-links-opacity"]:
            box = page.locator(selector).bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= width + 1, (width, selector, box)
        if screenshots and width in [1440, 390]:
            screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshots / f"historical-{width}.png"), full_page=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    directory = args.site_dir.resolve()
    source = Path(__file__).resolve().parents[1] / "results/figures/advanced/interactive_connectome_control_map.html"
    assert (directory / "archive/connectome-3d.html").read_bytes() == source.read_bytes()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors, failures, console_errors = [], [], []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=["--no-sandbox", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
            page.on("response", lambda response: failures.append(response.url) if response.status >= 400 else None)
            run_checks(page, f"http://127.0.0.1:{server.server_port}/", args.screenshots)
            browser.close()
        assert not errors, errors
        assert not console_errors, console_errors
        assert not failures, failures
        print(json.dumps({"passed": True, "archive_unchanged": True, "layers": 3,
                          "widths": [390, 720, 1440], "coordinates_and_roles_preserved": True,
                          "browser_errors": errors, "console_errors": console_errors, "failed_requests": failures}, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
