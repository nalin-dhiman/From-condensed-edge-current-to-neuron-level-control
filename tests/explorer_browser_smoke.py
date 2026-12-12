#!/usr/bin/env python3
"""Exercise actual browser controls, responsive layout, and the offline build."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    directory = args.site_dir.resolve()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    errors = []
    failures = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("response", lambda response: failures.append(response.url) if response.status >= 400 else None)
            page.goto(base)
            page.wait_for_function("document.querySelector('#condition').disabled === false")
            page.click("#tab-results")
            assert page.locator("#condition option").count() == 13
            assert "5.373%" in page.locator("#condition-metrics").inner_text()
            assert page.locator("#ranking-chart button").count() == 12
            assert page.locator("#target-chart .bar-row").count() == 15
            assert page.locator("#ranking-chart").bounding_box()["y"] < 400
            assert not page.evaluate("Array.from(document.querySelectorAll('*')).some(node => getComputedStyle(node).backgroundImage.includes('gradient'))")
            if args.screenshots:
                args.screenshots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(args.screenshots / "desktop.png"), full_page=True)
                page.screenshot(path=str(args.screenshots / "preview.png"), clip={"x": 0, "y": 0, "width": 1440, "height": 960})
            # Every condition must populate its metadata, ranks, targets and selected body.
            for option in page.locator("#condition option").all():
                value = option.get_attribute("value")
                page.select_option("#condition", value)
                assert page.locator("#ranking-chart button").count() == 12, value
                assert page.locator("#candidate-detail .detail-grid").count() == 1, value
                assert "NaN" not in page.locator("#results").inner_text(), value
            page.select_option("#condition", "whole_cns_fixed15_closed")
            page.fill("#candidate-search", "Li39")
            assert page.locator("#candidate-table tr").count() >= 1
            page.get_by_role("button", name="Li39 · 10051", exact=True).click()
            assert "10051" in page.locator("#candidate-name").inner_text()
            assert page.locator("#decomposition-chart .bar-row").count() == 15
            page.fill("#candidate-search", "unlikely_missing_body")
            assert "No matches" in page.locator("#candidate-table").inner_text()
            page.fill("#candidate-search", "")
            page.select_option("#candidate-sort", "in_strength")
            page.click("#more-candidates")
            assert page.locator("#candidate-table tr").count() == 60
            page.click("#tab-compare")
            assert page.locator("#comparison-table tr").count() == 5
            page.select_option("#compare-candidate", "10764")
            assert "5.6854%" in page.locator("#comparison-table").inner_text()
            page.select_option("#compare-mode", "native")
            assert page.locator("#comparison-table tr").count() == 13
            page.click("#tab-simulator")
            page.select_option("#toy-rule", "closed")
            page.locator("#toy-horizon").fill("2")
            assert "45.00%" in page.locator("#toy-metrics").inner_text()
            assert "0.00%" in page.locator("#toy-metrics").inner_text()
            page.select_option("#toy-rule", "budget")
            assert "11.25%" in page.locator("#toy-metrics").inner_text()
            page.locator("#toy-block").fill("0")
            assert page.locator("#toy-metrics strong").nth(0).inner_text() == page.locator("#toy-metrics strong").nth(1).inner_text()
            page.click("#toy-sample")
            sampled = page.locator("#toy-sample-result").inner_text()
            assert "10,000" in sampled and "20261212" in sampled and "Wilson" in sampled
            page.click("#toy-sample")
            assert sampled == page.locator("#toy-sample-result").inner_text()
            page.click("#toy-stop")
            page.select_option("#toy-intervention", "remove")
            assert page.locator("#toy-block-label").is_hidden()
            page.click("#toy-reset")
            assert page.input_value("#toy-horizon") == "10"
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "simulator.png"), full_page=True)
            # Arrow keys are usable without a pointer.
            page.focus("#tab-simulator")
            page.keyboard.press("Home")
            assert page.locator("#tab-connectome").get_attribute("aria-selected") == "true"
            page.click("#tab-results")
            assert page.locator("#tab-results").get_attribute("aria-selected") == "true"
            # Narrow viewports must have no document overflow in any tab.
            for width in [390, 720, 1024]:
                page.set_viewport_size({"width": width, "height": 844})
                for tab in ["results", "compare", "simulator"]:
                    page.click("#tab-" + tab)
                    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (width, tab)
            page.set_viewport_size({"width": 390, "height": 844})
            page.click("#tab-results")
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "mobile.png"), full_page=True)
            # The standalone download works from file://, with network disabled.
            offline = browser.new_page()
            offline.on("pageerror", lambda error: errors.append(str(error)))
            offline.route("http://**/*", lambda route: route.abort())
            offline.route("https://**/*", lambda route: route.abort())
            offline.goto((directory / "explorer-offline.html").as_uri())
            offline.wait_for_function("document.querySelector('#condition').disabled === false")
            assert offline.locator("#ranking-chart button").count() == 12
            offline.click("#tab-simulator")
            offline.click("#toy-sample")
            assert "10,000" in offline.locator("#toy-sample-result").inner_text()
            # Archive wrapper and original embedded HTML are available.
            response = page.request.get(base + "historical.html")
            assert response.ok and "17-target" in response.text()
            response = page.request.get(base + "archive/connectome-3d.html")
            assert response.ok and "Plotly.newPlot" in response.text()
            browser.close()
        assert not errors, errors
        assert not failures, failures
        print(json.dumps({"passed": True, "conditions": 13, "widths": [390, 720, 1024, 1440], "offline": True, "browser_errors": errors, "failed_requests": failures}, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
