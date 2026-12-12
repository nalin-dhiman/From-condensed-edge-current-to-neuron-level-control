#!/usr/bin/env python3
"""Exercise graph editing, exact reruns, and responsive/offline browser operation."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import tempfile
import threading
from collections import Counter
from pathlib import Path

from playwright.sync_api import sync_playwright


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def state(page):
    return page.evaluate("window.GraphLab.getState()")


def result(page):
    return state(page)["result"]


def node_id(node):
    return str(node.get("id", node.get("bodyId")))


def edge_ids(edge, nodes):
    if isinstance(edge, list):
        source, target = edge[:2]
    else:
        source = edge.get("source", edge.get("from"))
        target = edge.get("target", edge.get("to"))
    ids = {node_id(node) for node in nodes}

    def resolve(value):
        return str(value) if str(value) in ids else node_id(nodes[int(value)])

    return resolve(source), resolve(target)


def select_node(page, body):
    page.evaluate("body => window.GraphLab.selectNode(body)", body)


def select_edge(page, source, target):
    page.evaluate("ids => window.GraphLab.selectEdge(...ids)", [source, target])


def assert_finite_result(page):
    values = result(page)
    assert 0 <= values["baselineSuccess"] <= 1
    assert 0 <= values["interventionSuccess"] <= 1
    assert page.evaluate("Number.isFinite(window.GraphLab.getState().result.absoluteLoss)")
    assert "NaN" not in page.locator("#graph-metrics").inner_text()
    assert "Infinity" not in page.locator("#graph-metrics").inner_text()


def color_legend(page):
    return page.locator("#graph-color-legend .graph-color-key").evaluate_all(
        "keys => keys.map(key => ({category: key.dataset.category, color: key.dataset.color, count: Number(key.dataset.count)}))"
    )


def appearance(page):
    return page.evaluate("window.GraphLab.exportScenario().view.appearance")


def set_color(page, selector, value):
    # Native color pickers are platform UI; exercise the actual input events.
    page.locator(selector).first.evaluate("(input, color) => { input.value = color; input.dispatchEvent(new Event('input', {bubbles: true})); input.dispatchEvent(new Event('change', {bubbles: true})); }", value)


def canvas_pixels(page):
    return page.evaluate("async () => { await new Promise(requestAnimationFrame); await new Promise(requestAnimationFrame); return document.querySelector('#graph-canvas').toDataURL(); }")


def assert_appearance_controls(page):
    """The controls change rendered pixels while retaining the scientific model."""
    saved = page.evaluate("window.GraphLab.exportScenario()")
    before_result, before_settings = result(page), state(page)["settings"]
    assert page.locator("#graph-appearance").is_hidden()
    page.click("#graph-appearance-toggle")
    assert page.locator("#graph-appearance").is_visible()
    page.keyboard.press("Escape")
    assert page.locator("#graph-appearance").is_hidden()
    page.click("#graph-appearance-toggle")
    page.click("#graph-appearance-close")
    assert page.locator("#graph-appearance").is_hidden()
    page.click("#graph-appearance-toggle")
    assert page.locator("#graph-neurons-visible").is_checked()
    assert page.locator("#graph-context-visible").is_checked()
    assert page.locator("#graph-edges-visible").is_checked()

    context_rows = page.locator("#graph-context-legend .graph-color-key").evaluate_all(
        "keys => keys.map(key => ({category: key.dataset.category, color: key.dataset.color, count: Number(key.dataset.count)}))"
    )
    assert len(context_rows) > 1
    assert sum(row["count"] for row in context_rows) == 4000
    assert len({row["category"] for row in context_rows}) == len(context_rows)

    # The quick actions operate across every layer, without requiring users to
    # configure separate foreground, context, and connection controls first.
    for selector in ["#graph-neurons-visible", "#graph-context-visible", "#graph-edges-visible"]:
        page.locator(selector).uncheck()
    page.click("#graph-show-all")
    assert all(appearance(page)[key] for key in ["neuronsVisible", "contextVisible", "edgesVisible"])
    set_color(page, "#graph-all-color", "#466aac")
    page.click("#graph-color-all")
    assert page.input_value("#graph-color-mode") == "single"
    assert appearance(page)["contextMode"] == "single"
    assert all(appearance(page)[key] == "#466aac" for key in ["neuronColor", "contextColor", "edgeColor"])
    before_frame = canvas_pixels(page)
    page.click("#graph-fit-context")
    assert page.evaluate("window.GraphLab.exportScenario().view.frameContext") is True
    assert canvas_pixels(page) != before_frame
    assert result(page) == before_result
    assert state(page)["settings"] == before_settings
    page.evaluate("scenario => window.GraphLab.importScenario(scenario)", saved)

    # Dimming and hiding each visible layer must produce an actual image change.
    for selector, operation in [
        ("#graph-node-opacity", lambda: page.locator("#graph-node-opacity").fill("20")),
        ("#graph-neurons-visible", lambda: page.locator("#graph-neurons-visible").uncheck()),
        ("#graph-context-opacity", lambda: page.locator("#graph-context-opacity").fill("10")),
        ("#graph-context-visible", lambda: page.locator("#graph-context-visible").uncheck()),
        ("#graph-edge-opacity", lambda: page.locator("#graph-edge-opacity").fill("90")),
        ("#graph-edges-visible", lambda: page.locator("#graph-edges-visible").uncheck()),
        ("#graph-background", lambda: set_color(page, "#graph-background", "#edf2f3")),
    ]:
        before_pixels = canvas_pixels(page)
        operation()
        assert canvas_pixels(page) != before_pixels, selector
        assert result(page) == before_result, selector
        assert state(page)["settings"] == before_settings, selector
        page.evaluate("scenario => window.GraphLab.importScenario(scenario)", saved)

    # A global color reaches all modeled bodies; per-class colors also apply to
    # the context class, with independent layer opacity and marker size.
    set_color(page, "#graph-neuron-color", "#ad2463")
    assert page.input_value("#graph-color-mode") == "single"
    assert appearance(page)["neuronColor"] == "#ad2463"
    page.select_option("#graph-color-mode", "class")
    first_key = page.locator("#graph-color-legend .graph-color-key").first
    category = first_key.get_attribute("data-category")
    set_color(page, "#graph-color-legend .graph-color-key input", "#442c8b")
    assert appearance(page)["palette"]["class"][category] == "#442c8b"
    assert next(row for row in color_legend(page) if row["category"] == category)["color"] == "#442c8b"
    context_matching = page.locator("#graph-context-legend .graph-color-key").evaluate_all(
        "(keys, category) => keys.filter(key => key.dataset.category === category).map(key => key.dataset.color)", category
    )
    assert all(color == "#442c8b" for color in context_matching)
    page.select_option("#graph-context-mode", "single")
    set_color(page, "#graph-context-color", "#28646b")
    set_color(page, "#graph-edge-color", "#344f85")
    for selector, value in [("#graph-context-size", "200"), ("#graph-edge-width", "175"), ("#graph-contrast", "145")]:
        page.locator(selector).fill(value)
    assert result(page) == before_result
    assert state(page)["settings"] == before_settings
    modified = page.evaluate("window.GraphLab.exportScenario()")
    assert modified["view"]["appearance"] != saved["view"]["appearance"]
    page.click("#graph-appearance-reset")
    assert appearance(page) == saved["view"]["appearance"]
    page.evaluate("scenario => window.GraphLab.importScenario(scenario)", modified)
    assert appearance(page) == modified["view"]["appearance"]
    assert result(page) == before_result
    page.evaluate("scenario => window.GraphLab.importScenario(scenario)", saved)
    page.click("#graph-appearance-toggle")
    assert page.locator("#graph-appearance").is_hidden()


def assert_color_controls(page):
    """Display choices preserve computation, and legend counts describe the graph."""
    snapshot = state(page)
    nodes = snapshot["dataset"]["nodes"]
    before_result, before_settings = snapshot["result"], snapshot["settings"]
    class_counts = Counter(node.get("superclass") or "unknown" for node in nodes)
    type_counts = Counter(node.get("type") or "Untyped" for node in nodes)
    for mode in ["class", "type", "type-all", "single"]:
        page.select_option("#graph-color-mode", mode)
        rows = color_legend(page)
        assert rows, mode
        assert all(row["color"] and row["count"] > 0 for row in rows), rows
        assert sum(row["count"] for row in rows) == len(nodes), mode
        assert len({row["category"] for row in rows}) == len(rows), mode
        if mode == "class":
            assert {row["category"]: row["count"] for row in rows} == dict(class_counts)
            assert len({row["color"] for row in rows}) == len(rows)
        elif mode == "type":
            assert len(rows) <= 9
            named = [row for row in rows if row["category"] != "Other types"]
            assert len(named) <= 8
            for row in named:
                assert type_counts[row["category"]] == row["count"], row
            grouped = next((row for row in rows if row["category"] == "Other types"), None)
            if grouped:
                assert grouped["count"] == len(nodes) - sum(row["count"] for row in named)
            # Focusing a different body must not silently recolor the type groups.
            for node in [nodes[0], nodes[-1]]:
                select_node(page, node_id(node))
                assert color_legend(page) == rows
        elif mode == "type-all":
            all_type_counts = Counter(node.get("type") or "__untyped" for node in nodes)
            assert {row["category"]: row["count"] for row in rows} == dict(all_type_counts)
        else:
            assert len(rows) == 1
        assert result(page) == before_result, mode
        assert state(page)["settings"] == before_settings, mode
    page.select_option("#graph-color-mode", "class")
    for size in ["25", "175", "80"]:
        page.locator("#graph-node-size").fill(size)
        assert page.input_value("#graph-node-size") == size
        assert result(page) == before_result
        assert state(page)["settings"] == before_settings


def run_checks(page, base, screenshots=None):
    page.goto(base)
    page.wait_for_function("window.GraphLab && window.GraphLab.getState().result")
    assert page.locator("#tab-connectome").get_attribute("aria-selected") == "true"
    assert page.locator("#connectome").is_visible()
    assert page.locator("#graph-preset option").count() >= 3
    assert not page.evaluate("Array.from(document.querySelectorAll('*')).some(n => getComputedStyle(n).backgroundImage.includes('gradient'))")
    canvas = page.locator("#graph-canvas")
    assert canvas.bounding_box()["width"] >= 500
    assert canvas.bounding_box()["height"] >= 300
    assert_finite_result(page)
    assert page.input_value("#graph-color-mode") == "class"
    assert page.input_value("#graph-node-size") == "80"
    assert_appearance_controls(page)

    # Every actual-connectome preset has a populated network and a finite result.
    preset_ids = [option.get_attribute("value") for option in page.locator("#graph-preset option").all()]
    for preset in preset_ids:
        page.select_option("#graph-preset", preset)
        page.wait_for_function("id => window.GraphLab.getState().datasetId === id", arg=preset)
        snapshot = state(page)
        assert len(snapshot["dataset"]["nodes"]) >= 20, preset
        assert len(snapshot["dataset"]["edges"]) >= 20, preset
        assert_finite_result(page)
        assert_color_controls(page)
    page.select_option("#graph-preset", preset_ids[0])
    page.click("#graph-reset")

    # Rendering density and camera changes must not change the mathematical graph.
    before = result(page)
    page.locator("#graph-density").fill("100")
    assert result(page) == before
    page.locator("#graph-density").fill("1200")
    assert result(page) == before
    page.select_option("#graph-view", "somata")
    assert result(page) == before
    page.select_option("#graph-view", "topology")
    assert result(page) == before
    original_camera = page.evaluate("window.GraphLab.exportScenario().view.camera")
    canvas.focus()
    page.keyboard.press("ArrowRight")
    assert page.evaluate("window.GraphLab.exportScenario().view.camera.yaw") != original_camera["yaw"]
    canvas.hover()
    page.mouse.wheel(0, -150)
    page.wait_for_timeout(40)
    assert page.evaluate("window.GraphLab.exportScenario().view.camera.zoom") > original_camera["zoom"]
    page.click("#graph-labels")
    assert page.locator("#graph-labels").get_attribute("aria-pressed") == "true"
    page.click("#graph-labels")
    page.click("#graph-spin")
    assert page.locator("#graph-spin").get_attribute("aria-pressed") == "true"
    page.click("#graph-spin")
    page.click("#graph-fit")
    zoom_before = page.evaluate("window.GraphLab.exportScenario().view.camera.zoom")
    page.click("#graph-zoom-in")
    assert page.evaluate("window.GraphLab.exportScenario().view.camera.zoom") > zoom_before
    page.click("#graph-zoom-out")
    assert abs(page.evaluate("window.GraphLab.exportScenario().view.camera.zoom") - zoom_before) < 1e-12
    assert result(page) == before
    with page.expect_download() as snapshot_download:
        page.click("#graph-snapshot")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_path = Path(tmp) / "graph.png"
        snapshot_download.value.save_as(snapshot_path)
        assert snapshot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Exact access is monotone in the horizon, and budget access cannot exceed
    # the row-normalized result for the same retained edges and source/target sets.
    page.select_option("#graph-rule", "budget")
    page.locator("#graph-horizon").fill("1")
    one_step = result(page)["baselineSuccess"]
    page.locator("#graph-horizon").fill("50")
    budget_result = result(page)
    budget = budget_result["baselineSuccess"]
    assert budget + 1e-13 >= one_step
    page.select_option("#graph-rule", "closed")
    closed_result = result(page)
    assert closed_result["baselineSuccess"] + 1e-13 >= budget
    assert 0 <= budget_result["sourceOutputCoverage"] <= 1
    assert closed_result["sourceOutputCoverage"] == budget_result["sourceOutputCoverage"]

    # Node actions operate on actual body IDs, then run the exact model.
    snapshot = state(page)
    nodes = snapshot["dataset"]["nodes"]
    first = next(node_id(node) for node in nodes if node_id(node) not in snapshot["settings"]["targets"])
    select_node(page, first)
    assert first in page.locator("#graph-selected").inner_text()
    page.fill("#graph-search", first)
    page.click("#graph-focus")
    assert str(state(page)["selectedNode"]) == first
    for selector in ["#graph-source", "#graph-target"]:
        previous = state(page)["settings"]
        page.click(selector)
        assert state(page)["settings"] != previous, selector
        page.click(selector)
    page.click("#graph-target")
    assert page.locator("#graph-block").is_disabled()
    page.click("#graph-target")
    assert page.locator("#graph-block").is_enabled()
    page.click("#graph-block")
    blocked = result(page)
    assert blocked["interventionSuccess"] <= blocked["baselineSuccess"] + 1e-13
    page.click("#graph-block")

    # Clicking an existing edge exposes its weight, and editing it survives a
    # downloadable, importable scenario (all browser calculations are local).
    source, target = edge_ids(snapshot["dataset"]["edges"][0], nodes)
    select_edge(page, source, target)
    page.wait_for_selector("#graph-edge-weight:visible")
    old_weight = float(page.input_value("#graph-edge-weight"))
    page.fill("#graph-edge-weight", str(max(1, old_weight * 2)))
    page.click("#graph-edge-apply")
    page.select_option("#graph-color-mode", "type")
    page.locator("#graph-node-size").fill("145")
    page.click("#graph-appearance-toggle")
    page.locator("#graph-node-opacity").fill("85")
    page.locator("#graph-context-opacity").fill("75")
    page.locator("#graph-edge-opacity").fill("70")
    set_color(page, "#graph-background", "#f4f7f8")
    set_color(page, "#graph-color-legend .graph-color-key input", "#975623")
    saved = page.evaluate("window.GraphLab.exportScenario()")
    assert saved["view"]["colorMode"] == "type"
    assert saved["view"]["nodeScale"] == 145
    saved_result = result(page)
    with page.expect_download() as downloaded:
        page.click("#graph-export")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scenario.json"
        downloaded.value.save_as(path)
        exported = json.loads(path.read_text())
        assert exported["settings"] == saved["settings"]
        assert exported["view"]["colorMode"] == saved["view"]["colorMode"]
        assert exported["view"]["nodeScale"] == saved["view"]["nodeScale"]
        assert exported["view"]["appearance"] == saved["view"]["appearance"]
        page.select_option("#graph-color-mode", "single")
        page.locator("#graph-node-size").fill("75")
        page.click("#graph-reset")
        page.set_input_files("#graph-import", str(path))
        page.wait_for_function("expected => JSON.stringify(window.GraphLab.exportScenario().settings) === JSON.stringify(expected)", arg=saved["settings"])
        assert result(page) == saved_result
        assert page.input_value("#graph-color-mode") == "type"
        assert page.input_value("#graph-node-size") == "145"
        assert appearance(page) == saved["view"]["appearance"]

    # Earlier scenarios have no color/size fields and remain loadable with clear defaults.
    old_scenario = json.loads(json.dumps(saved))
    del old_scenario["view"]["colorMode"]
    del old_scenario["view"]["nodeScale"]
    del old_scenario["view"]["appearance"]
    page.evaluate("scenario => window.GraphLab.importScenario(scenario)", old_scenario)
    assert result(page) == saved_result
    assert state(page)["settings"] == saved["settings"]
    assert page.input_value("#graph-color-mode") == "class"
    assert page.input_value("#graph-node-size") == "80"
    assert appearance(page)["nodeOpacity"] == 100
    assert appearance(page)["contextOpacity"] == 65
    assert appearance(page)["edgeOpacity"] == 40
    assert appearance(page)["palette"] == {"class": {}, "type": {}}
    page.evaluate("scenario => window.GraphLab.importScenario(scenario)", saved)

    # Invalid imports must be rejected before they replace any active model,
    # result, selection, or visible control value.
    invalid_imports = []
    missing_settings = json.loads(json.dumps(saved))
    del missing_settings["settings"]
    invalid_imports.append(missing_settings)
    null_settings = json.loads(json.dumps(saved))
    null_settings["settings"] = None
    invalid_imports.append(null_settings)
    incomplete_settings = json.loads(json.dumps(saved))
    del incomplete_settings["settings"]["blocked"]
    invalid_imports.append(incomplete_settings)
    for key, value in [("minSynapses", 2), ("horizon", 0)]:
        invalid = json.loads(json.dumps(saved))
        invalid["settings"][key] = value
        invalid_imports.append(invalid)
    oversized_weight = json.loads(json.dumps(saved))
    oversized_weight["settings"]["edgeOverrides"][source + ">" + target] = 100000001
    invalid_imports.append(oversized_weight)
    wrong_graph_fingerprint = json.loads(json.dumps(saved))
    wrong_graph_fingerprint["dataset_sha256"] = "0"
    invalid_imports.append(wrong_graph_fingerprint)
    for key, value in [("nodeOpacity", 101), ("contextVisible", "yes"), ("edgeColor", "invalid"), ("contrast", 0)]:
        invalid = json.loads(json.dumps(saved))
        invalid["view"]["appearance"][key] = value
        invalid_imports.append(invalid)
    invalid_palette = json.loads(json.dumps(saved))
    invalid_palette["view"]["appearance"]["palette"]["class"]["visual_projection"] = "#oops"
    invalid_imports.append(invalid_palette)
    stable_state = state(page)
    stable_controls = {selector: page.input_value(selector)
                       for selector in ["#graph-preset", "#graph-rule", "#graph-horizon", "#graph-threshold", "#graph-view", "#graph-color-mode", "#graph-node-size", "#graph-node-opacity", "#graph-context-opacity", "#graph-edge-opacity", "#graph-background"]}
    for invalid in invalid_imports:
        rejected = page.evaluate("scenario => { try { window.GraphLab.importScenario(scenario); return false; } catch (error) { return typeof error.message === 'string' && error.message.length > 0; } }", invalid)
        assert rejected, invalid.get("settings")
        assert state(page) == stable_state
        assert {selector: page.input_value(selector) for selector in stable_controls} == stable_controls
        assert appearance(page) == saved["view"]["appearance"]
    page.click("#graph-appearance-toggle")

    # A valid source with no direct target connection has zero one-step access.
    # The software must show an undefined relative loss cleanly and stop sampling.
    target_ids = set(saved["settings"]["targets"])
    direct_sources = {edge_ids(edge, nodes)[0] for edge in snapshot["dataset"]["edges"]
                      if edge_ids(edge, nodes)[1] in target_ids}
    zero_source = next((node_id(node) for node in nodes
                        if node_id(node) not in target_ids | direct_sources), None)
    if zero_source:
        zero = json.loads(json.dumps(saved))
        zero["settings"].update(sources=[zero_source], horizon=1, blocked=[])
        page.evaluate("scenario => window.GraphLab.importScenario(scenario)", zero)
        assert result(page)["baselineSuccess"] == 0
        assert result(page)["relativeLoss"] is None
        assert page.locator("#graph-sample").is_disabled()
        assert_finite_result(page)
        page.evaluate("scenario => window.GraphLab.importScenario(scenario)", saved)

    # Thresholding changes the model, unlike the separate visual edge limit.
    page.select_option("#graph-threshold", "5")
    assert_finite_result(page)
    page.click("#graph-reset")
    if result(page)["interventionSuccess"] > 0:
        page.click("#graph-sample")
        assert page.locator("#graph-stop").is_visible()
        page.click("#graph-stop")
        page.click("#graph-screen")
        page.wait_for_function("document.querySelectorAll('#graph-screen-list button').length === 12")
        assert page.locator("#graph-screen-results").is_visible()
        screened = result(page)
        page.locator("#graph-screen-list button").first.click()
        assert result(page) == screened
        assert "NaN" not in page.locator("#graph-screen-list").inner_text()

    # Clearing a role set creates a recoverable edit state, not a broken app.
    # Reassign a source and target directly in the graph inspector to recover.
    page.click("#graph-clear-sources")
    assert state(page)["result"] is None
    assert "source" in page.locator("#graph-status").inner_text().lower()
    assert page.locator("#graph-sample").is_disabled()
    select_node(page, first)
    page.click("#graph-source")
    assert_finite_result(page)
    page.click("#graph-clear-targets")
    assert state(page)["result"] is None
    assert "target" in page.locator("#graph-status").inner_text().lower()
    other = next(node_id(node) for node in nodes if node_id(node) != first)
    select_node(page, other)
    page.click("#graph-target")
    assert_finite_result(page)
    page.click("#graph-reset")

    if screenshots:
        screenshots.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(screenshots / "graph-desktop.png"), full_page=True)
        page.screenshot(path=str(screenshots / "preview.png"), clip={"x": 0, "y": 0, "width": 1440, "height": 980})
    for width in [390, 720, 1024]:
        page.set_viewport_size({"width": width, "height": 844})
        page.click("#graph-appearance-toggle")
        page.locator("#graph-context-legend").evaluate("legend => { for (let parent = legend.parentElement; parent; parent = parent.parentElement) if (parent.tagName === 'DETAILS') parent.open = true; }")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        assert canvas.bounding_box()["width"] > 250, width
        for selector in ["#graph-preset", "#graph-search", "#graph-source", "#graph-target", "#graph-block", "#graph-color-mode", "#graph-node-size", "#graph-color-legend", "#graph-appearance", "#graph-context-legend", "#graph-node-opacity", "#graph-context-opacity", "#graph-edge-opacity", "#graph-contrast", "#graph-background"]:
            box = page.locator(selector).bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= width + 1, (width, selector, box)
        page.click("#graph-appearance-toggle")
    if screenshots:
        page.set_viewport_size({"width": 390, "height": 844})
        page.screenshot(path=str(screenshots / "graph-mobile.png"), full_page=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    directory = args.site_dir.resolve()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    errors, failures = [], []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("response", lambda response: failures.append(response.url) if response.status >= 400 else None)
            run_checks(page, base, args.screenshots)
            offline = browser.new_page(viewport={"width": 1440, "height": 1100})
            offline.on("pageerror", lambda error: errors.append(str(error)))
            offline.route("http://**/*", lambda route: route.abort())
            offline.route("https://**/*", lambda route: route.abort())
            offline.goto((directory / "explorer-offline.html").as_uri())
            offline.wait_for_function("window.GraphLab && window.GraphLab.getState().result")
            assert offline.locator("#tab-connectome").get_attribute("aria-selected") == "true"
            assert len(state(offline)["dataset"]["nodes"]) >= 20
            assert_appearance_controls(offline)
            assert_color_controls(offline)
            offline.locator("#graph-horizon").fill("20")
            assert_finite_result(offline)
            browser.close()
        assert not errors, errors
        assert not failures, failures
        print(json.dumps({"passed": True, "graph_presets": 3, "widths": [390, 720, 1024, 1440], "scenario_roundtrip": True, "appearance_controls": True, "offline": True, "browser_errors": errors, "failed_requests": failures}, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
